import torch
import torch.nn.functional as F
import numpy as np
import logging
import os
import time
import copy
import pandas as pd

from sklearn.cluster import KMeans
from tqdm import trange, tqdm
from losses import loss_map
from utils.functions import save_model, restore_model, set_torch_seed
from transformers import BertTokenizer

from backbones.base import freeze_bert_parameters
from sklearn.neighbors import NearestNeighbors, KDTree

from utils.metrics import clustering_score
from .pretrain import PretrainUMCManager

from data.utils import get_dataloader
from .utils import *  # set_optimizer, view_generator, get_pseudo_dataloader


class UMCManager:

    def __init__(self, args, data, model):

        # run (or restore) pretrain
        pretrain_manager = PretrainUMCManager(args, data, model)

        set_torch_seed(args.seed)

        self.logger = logging.getLogger(args.logger_name)
        self.device, self.model = model.device, model.model

        mm_dataloader = get_dataloader(args, data.mm_data)
        self.train_dataloader, self.test_dataloader = mm_dataloader['train'], mm_dataloader['test']
        self.train_outputs = data.train_outputs

        self.criterion = loss_map['CrossEntropyLoss']
        self.contrast_criterion = loss_map['SupConLoss']
        self.mse_criterion = loss_map['MSELoss']

        self.tokenizer = BertTokenizer.from_pretrained(
            args.pretrained_bert_model, do_lower_case=True
        )
        self.generator = view_generator(self.tokenizer, args)
        self.centroids = None

        self.num_labels = args.num_labels

        if args.pretrain:
            self.pretrained_model = pretrain_manager.model
            self.load_pretrained_model(self.pretrained_model)
        else:
            self.pretrained_model = restore_model(
                pretrain_manager.model,
                os.path.join(args.model_output_path, 'pretrain'),
                self.device
            )

        if args.train:
            args.num_train_epochs = (1 - args.thres) / args.delta
            self.optimizer, self.scheduler = set_optimizer(args, self.model, args.lr)

            if args.freeze_train_bert_parameters:
                self.logger.info('Freeze all parameters but the last layer for efficiency (train)')
                self.model = freeze_bert_parameters(self.model, args.multimodal_method)

            self.load_pretrained_model(self.pretrained_model)
        else:
            self.model = restore_model(self.model, args.model_output_path, self.device)

        # ============= ANCHOR INIT =============
        self.anchor_use = getattr(args, "adaptive_anchor", False)
        if self.anchor_use:
            self.logger.info(">>> USING ADAPTIVE ANCHOR <<<")

            self.train_size = len(self.train_dataloader.dataset)
            self.scores_train = torch.zeros(self.train_size, 3, device=self.device)
            self.prev_weights_train = torch.full(
                (self.train_size, 3), 1.0 / 3.0, device=self.device
            )
            self.prev_anchor_train = -torch.ones(
                self.train_size, dtype=torch.long, device=self.device
            )

            # HARD-CODE FIRST TO AVOID ARGS CONFUSION
            self.tau_w = 0.5          # start < 1.0
            self.tau_w_decay = 0.98   # multiply each epoch
            self.tau_w_min = 0.3      # clamp lower bound
            self.ema_keep = 0.7
            self.anchor_floor = 0.02
            self.flip_penalty_lambda = 0.01

            # how model expects weights order: 'TAV' or 'TVA'
            self.anchor_weight_order = "TAV"

            self.logger.info(
                f"[ANCHOR INIT] tau_w={self.tau_w} "
                f"decay={self.tau_w_decay} min={self.tau_w_min} "
                f"ema={self.ema_keep} floor={self.anchor_floor} "
                f"order={self.anchor_weight_order}"
            )

            self.anchor_stats_train = {
                "epoch": [], "win_T": [], "win_A": [], "win_V": [],
                "flip_rate": [], "entropy": [], "tau_w": []
            }
        else:
            self.logger.info(">>> NOT USING ADAPTIVE ANCHOR <<<")

    # ----------------- CLUSTERING -----------------

    def clustering(self, args, init='k-means++', threshold=0.25):

        # IMPORTANT: feats come from _get_outputs with full-fusion features (no anchor)
        outputs = self._get_outputs(args, mode='train', return_feats=True)
        feats = outputs['feats']
        y_true = outputs['y_true']

        if init == 'k-means++':
            self.logger.info('Initializing centroids with K-means++...')
            start = time.time()
            km = KMeans(
                n_clusters=self.num_labels,
                n_jobs=-1,
                random_state=args.seed,
                init='k-means++'
            ).fit(feats)
            km_centroids, assign_labels = km.cluster_centers_, km.labels_
            end = time.time()
            self.logger.info('K-means++ used %s s', round(end - start, 2))
        elif init == 'centers':
            start = time.time()
            km = KMeans(
                n_clusters=self.num_labels,
                n_jobs=-1,
                random_state=args.seed,
                init=self.centroids
            ).fit(feats)
            km_centroids, assign_labels = km.cluster_centers_, km.labels_
            end = time.time()
            self.logger.info('K-means used %s s', round(end - start, 2))
        else:
            raise ValueError(f"Unknown init mechanism: {init}")

        self.centroids = km_centroids

        select_ids = []

        # high-quality sample selection (same as original UMC)
        for cluster_id in range(self.num_labels):
            cluster_samples = feats[assign_labels == cluster_id]
            pos = list(np.where(assign_labels == cluster_id)[0])

            cutoff = max(int(len(cluster_samples) * threshold), 1)
            k_candidate_proportions = np.arange(0.1, 0.32, 0.02).tolist()

            if cutoff == 1:
                select_ids.extend(pos)
            else:
                best_sorted_indices = None
                best_eval_score = 0
                best_k_cand = None

                for k_cand in k_candidate_proportions:
                    k = max(int(len(cluster_samples) * k_cand), 1)
                    nbrs = NearestNeighbors(
                        n_neighbors=k + 1,
                        algorithm='auto'
                    ).fit(cluster_samples)
                    distances, indices = nbrs.kneighbors(cluster_samples)

                    reachable_distances = np.mean(distances[:, 1:], axis=1)
                    density = 1 / reachable_distances
                    sorted_indices = np.argsort(density)

                    tmp_select_indices = sorted_indices[-cutoff:]
                    tmp_select_pos = [pos[i] for i in tmp_select_indices]

                    tmp_feats = feats[tmp_select_pos]
                    tmp_assign_labels = assign_labels[tmp_select_pos]

                    tree = KDTree(tmp_feats)
                    _, ind = tree.query(tmp_feats, k=2)
                    nearest_neighbor_distances = np.array([
                        tmp_feats[i] - tmp_feats[ind[i, 1]] for i in range(len(tmp_feats))
                    ])
                    tmp_eval_score = np.mean(np.linalg.norm(nearest_neighbor_distances, axis=1))

                    if tmp_eval_score > best_eval_score:
                        best_eval_score = tmp_eval_score
                        best_k_cand = k_cand
                        best_sorted_indices = sorted_indices

                select_indices = best_sorted_indices[-cutoff:]
                select_pos = [pos[i] for i in select_indices]
                select_ids.extend(select_pos)

        return np.array(assign_labels), select_ids, feats

    # ----------------- TRAINING LOOP -----------------

    def _train(self, args):

        self.model.to(self.device)

        for epoch in trange(int(args.num_train_epochs), desc='Epoch'):

            threshold = args.thres + args.delta * epoch
            init_mechanism = 'k-means++' if epoch == 0 else 'centers'
            pseudo_labels, select_ids, feats = self.clustering(
                args, init=init_mechanism, threshold=threshold
            )

            if epoch > 0:
                self.logger.info("***** Epoch: %s *****", str(epoch))
                self.logger.info('Supervised Training Loss: %f', np.round(tr_sup_loss, 5))
                if len(non_select_ids) != 0:
                    self.logger.info('Unsupervised Training Loss: %f', np.round(tr_unsup_loss, 5))

            # assign pseudo labels and selection indices
            self.train_outputs['label_ids'] = pseudo_labels
            self.train_outputs['select_ids'] = select_ids

            # supervised pseudo dataloader
            _, pseudo_sup_train_dataloader = get_pseudo_dataloader(
                args=args,
                train_outputs=self.train_outputs,
                mode='pretrain'
            )

            self.model.train()
            tr_sup_loss = 0.0
            nb_tr_steps = 0

            wins_counter = torch.zeros(3, device=self.device) if self.anchor_use else None
            flips_counter = 0
            entropy_accum = 0.0
            seen_samples = 0

            # ---------- SUPERVISED TRAINING ----------
            step_sup = 0
            for batch_sup in tqdm(pseudo_sup_train_dataloader, desc='Iteration'):

                text_feats = batch_sup['text_feats'].to(self.device)
                video_feats = batch_sup['video_feats'].to(self.device)
                audio_feats = batch_sup['audio_feats'].to(self.device)

                label_ids = batch_sup['label_ids'].to(self.device)
                # resolve global indices for this batch (index/idx/sample_idx)
                batch_indices = None
                for _k in ('index', 'idx', 'sample_idx'):
                    if _k in batch_sup:
                        batch_indices = batch_sup[_k].to(self.device)
                        break

                with torch.set_grad_enabled(True):
                    if self.anchor_use:
                        # unimodals
                        text_u, audio_u, video_u = self.model(
                            text_feats, video_feats, audio_feats, mode='unimodals'
                        )
                        zT = F.normalize(text_u)
                        zA = F.normalize(audio_u)
                        zV = F.normalize(video_u)

                        s_new = torch.stack((
                            F.cosine_similarity(zT, zA, dim=1) + F.cosine_similarity(zT, zV, dim=1),
                            F.cosine_similarity(zA, zT, dim=1) + F.cosine_similarity(zA, zV, dim=1),
                            F.cosine_similarity(zV, zT, dim=1) + F.cosine_similarity(zV, zA, dim=1)
                        ), dim=1)

                        if batch_indices is not None:
                            s_prev = self.scores_train.index_select(0, batch_indices).detach()
                            s_smooth = self.ema_keep * s_prev + (1.0 - self.ema_keep) * s_new
                            self.scores_train.index_copy_(0, batch_indices, s_smooth.detach())
                        else:
                            s_smooth = s_new

                        warmup_epochs = int(getattr(args, 'anchor_warmup_epochs', 2))
                        if epoch < warmup_epochs:
                            weights = torch.full(
                                (text_feats.size(0), 3),
                                1.0 / 3.0,
                                device=self.device
                            )
                        else:
                            # scores: (B, 3) in [T, A, V]
                            scores = s_smooth.detach()
                            # 1) sharpen using tau_w
                            scaled_scores = scores / self.tau_w
                            weights = torch.softmax(scaled_scores, dim=-1)
                            # 2) avoid zeroing a modality completely
                            if self.anchor_floor > 0:
                                weights = torch.clamp(weights, min=self.anchor_floor)
                                weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-8)

                        flip_penalty = 0.0
                        if batch_indices is not None:
                            w_prev = self.prev_weights_train.index_select(0, batch_indices)
                            flip_penalty = self.flip_penalty_lambda * (
                                (weights - w_prev) ** 2
                            ).sum(dim=1).mean()
                            prev_anchor = self.prev_anchor_train.index_select(0, batch_indices)
                            cur_anchor = weights.argmax(dim=1)
                            flips_counter += (
                                (prev_anchor != -1) & (prev_anchor != cur_anchor)
                            ).sum().item()
                            wins = torch.bincount(cur_anchor, minlength=3).to(self.device)
                            wins_counter[:3] += wins[:3]
                            ent = - (weights * weights.clamp_min(1e-8).log()).sum(dim=1).mean()
                            entropy_accum += ent.item() * text_feats.size(0)
                            seen_samples += text_feats.size(0)
                            # SAVE WEIGHTS + ANCHORS FOR THIS BATCH (direct indexing)
                            self.prev_weights_train[batch_indices] = weights.detach()
                            self.prev_anchor_train[batch_indices] = cur_anchor.detach()

                            # Optional debug for first batch of early epochs
                            if self.anchor_use and (epoch <= 2) and (step_sup == 0):
                                avg_batch_weights = weights.mean(dim=0)
                                self.logger.info(
                                    f"[DEBUG SUP] epoch {epoch}, first batch avg weights = {avg_batch_weights.tolist()}"
                                )

                        # View A: adaptive weighted fusion (ensure weight order matches model expectation)
                        if str(self.anchor_weight_order).upper() == 'TVA':
                            weights_for_model = weights[:, [0, 2, 1]]  # reorder from T,A,V -> T,V,A
                        else:
                            weights_for_model = weights
                        _, mlp_output_a = self.model(
                            text_feats, video_feats, audio_feats,
                            mode='weighted-fusion', weights=weights_for_model
                        )
                        # View B: modality dropout
                        drop_mode = torch.randint(0, 2, (1,), device=self.device).item()
                        if drop_mode == 0:
                            _, mlp_output_b = self.model(
                                text_feats,
                                video_feats,
                                torch.zeros_like(audio_feats).to(self.device),
                                mode='train-mm'
                            )
                        else:
                            _, mlp_output_b = self.model(
                                text_feats,
                                torch.zeros_like(video_feats).to(self.device),
                                audio_feats,
                                mode='train-mm'
                            )
                        # View C: full fusion
                        _, mlp_output_c = self.model(
                            text_feats, video_feats, audio_feats, mode='train-mm'
                        )

                        norm_a = F.normalize(mlp_output_a)
                        norm_b = F.normalize(mlp_output_b)
                        norm_c = F.normalize(mlp_output_c)

                        if getattr(args, 'anchor_dynamic_tau', False):
                            max_w = weights.max(dim=1).values
                            tau1 = 0.05 + 0.15 * (1.0 - max_w.mean().item())
                        else:
                            tau1 = args.train_temperature_sup

                        contrastive_logits = torch.cat(
                            (norm_a.unsqueeze(1), norm_b.unsqueeze(1), norm_c.unsqueeze(1)),
                            dim=1
                        )
                        loss_sup = self.contrast_criterion(
                            contrastive_logits,
                            labels=label_ids,
                            temperature=tau1,
                            device=self.device
                        )
                        loss = loss_sup + (flip_penalty if isinstance(flip_penalty, torch.Tensor) else 0.0)

                    else:
                        # baseline 3-view scheme
                        _, mlp_output_a = self.model(
                            text_feats,
                            torch.zeros_like(video_feats).to(self.device),
                            audio_feats,
                            mode='train-mm'
                        )
                        _, mlp_output_b = self.model(
                            text_feats,
                            video_feats,
                            torch.zeros_like(audio_feats).to(self.device),
                            mode='train-mm'
                        )
                        _, mlp_output_c = self.model(
                            text_feats, video_feats, audio_feats, mode='train-mm'
                        )

                        norm_a = F.normalize(mlp_output_a)
                        norm_b = F.normalize(mlp_output_b)
                        norm_c = F.normalize(mlp_output_c)

                        contrastive_logits = torch.cat(
                            (norm_a.unsqueeze(1), norm_b.unsqueeze(1), norm_c.unsqueeze(1)),
                            dim=1
                        )
                        loss_sup = self.contrast_criterion(
                            contrastive_logits,
                            labels=label_ids,
                            temperature=args.train_temperature_sup,
                            device=self.device
                        )
                        loss = loss_sup

                    self.optimizer.zero_grad()
                    loss.backward()

                    if args.grad_clip != -1.0:
                        torch.nn.utils.clip_grad_norm_(
                            [p for p in self.model.parameters() if p.requires_grad],
                            args.grad_clip
                        )

                    tr_sup_loss += loss.item()
                    nb_tr_steps += 1

                    self.optimizer.step()
                    self.scheduler.step()
                    torch.cuda.empty_cache()

                step_sup += 1

            tr_sup_loss /= nb_tr_steps

            # ---------- UNSUPERVISED TRAINING ----------
            non_select_ids = [i for i in range(len(pseudo_labels)) if i not in select_ids]
            unsup_pseudo_labels = pseudo_labels[non_select_ids]

            if len(non_select_ids) != 0:
                self.train_outputs['select_ids'] = non_select_ids
                _, pseudo_unsup_train_dataloader = get_pseudo_dataloader(
                    args=args,
                    train_outputs=self.train_outputs,
                    mode='pretrain'
                )

                tr_unsup_loss = 0.0
                nb_tr_steps = 0

                step_unsup = 0
                for batch_unsup in tqdm(pseudo_unsup_train_dataloader, desc='Iteration'):

                    unsup_text_feats = batch_unsup['text_feats'].to(self.device)
                    unsup_video_feats = batch_unsup['video_feats'].to(self.device)
                    unsup_audio_feats = batch_unsup['audio_feats'].to(self.device)

                    with torch.set_grad_enabled(True):
                        if self.anchor_use:
                            # resolve indices for unsupervised batch
                            unsup_batch_indices = None
                            for _k in ('index', 'idx', 'sample_idx'):
                                if _k in batch_unsup:
                                    unsup_batch_indices = batch_unsup[_k].to(self.device)
                                    break

                            text_u, audio_u, video_u = self.model(
                                unsup_text_feats, unsup_video_feats, unsup_audio_feats,
                                mode='unimodals'
                            )
                            zT = F.normalize(text_u)
                            zA = F.normalize(audio_u)
                            zV = F.normalize(video_u)

                            s_new = torch.stack((
                                F.cosine_similarity(zT, zA, dim=1) + F.cosine_similarity(zT, zV, dim=1),
                                F.cosine_similarity(zA, zT, dim=1) + F.cosine_similarity(zA, zV, dim=1),
                                F.cosine_similarity(zV, zT, dim=1) + F.cosine_similarity(zV, zA, dim=1)
                            ), dim=1)

                            if unsup_batch_indices is not None:
                                s_prev = self.scores_train.index_select(0, unsup_batch_indices).detach()
                                s_smooth = self.ema_keep * s_prev + (1.0 - self.ema_keep) * s_new
                                self.scores_train.index_copy_(0, unsup_batch_indices, s_smooth.detach())
                            else:
                                s_smooth = s_new

                            warmup_epochs = int(getattr(args, 'anchor_warmup_epochs', 2))
                            if epoch < warmup_epochs:
                                weights = torch.full(
                                    (unsup_text_feats.size(0), 3),
                                    1.0 / 3.0,
                                    device=self.device
                                )
                            else:
                                # scores: (B, 3) in [T, A, V]
                                scores = s_smooth.detach()
                                # 1) sharpen using tau_w
                                scaled_scores = scores / self.tau_w
                                weights = torch.softmax(scaled_scores, dim=-1)
                                # 2) avoid zeroing a modality completely
                                if self.anchor_floor > 0:
                                    weights = torch.clamp(weights, min=self.anchor_floor)
                                    weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-8)

                            # SAVE WEIGHTS + ANCHORS FOR THIS UNSUP BATCH TOO
                            if unsup_batch_indices is not None:
                                anchor_idx = weights.argmax(dim=-1)
                                self.prev_weights_train[unsup_batch_indices] = weights.detach()
                                self.prev_anchor_train[unsup_batch_indices] = anchor_idx.detach()

                                if self.anchor_use and (epoch <= 2) and (step_unsup == 0):
                                    avg_batch_weights = weights.mean(dim=0)
                                    self.logger.info(
                                        f"[DEBUG UNSUP] epoch {epoch}, first unsup batch avg weights = {avg_batch_weights.tolist()}"
                                    )

                            # View A: weighted fusion (ensure weight order matches model expectation)
                            if str(self.anchor_weight_order).upper() == 'TVA':
                                weights_for_model = weights[:, [0, 2, 1]]
                            else:
                                weights_for_model = weights
                            _, mlp_output_a = self.model(
                                unsup_text_feats, unsup_video_feats, unsup_audio_feats,
                                mode='weighted-fusion', weights=weights_for_model
                            )
                            # View B: modality dropout
                            drop_mode = torch.randint(0, 2, (1,), device=self.device).item()
                            if drop_mode == 0:
                                _, mlp_output_b = self.model(
                                    unsup_text_feats,
                                    unsup_video_feats,
                                    torch.zeros_like(unsup_audio_feats).to(self.device),
                                    mode='train-mm'
                                )
                            else:
                                _, mlp_output_b = self.model(
                                    unsup_text_feats,
                                    torch.zeros_like(unsup_video_feats).to(self.device),
                                    unsup_audio_feats,
                                    mode='train-mm'
                                )
                            # View C: full fusion
                            _, mlp_output_c = self.model(
                                unsup_text_feats,
                                unsup_video_feats,
                                unsup_audio_feats,
                                mode='train-mm'
                            )

                            norm_a = F.normalize(mlp_output_a)
                            norm_b = F.normalize(mlp_output_b)
                            norm_c = F.normalize(mlp_output_c)

                            if getattr(args, 'anchor_dynamic_tau', False):
                                max_w = weights.max(dim=1).values
                                tau1 = 0.05 + 0.15 * (1.0 - max_w.mean().item())
                            else:
                                tau1 = args.train_temperature_unsup

                            contrastive_logits = torch.cat(
                                (norm_a.unsqueeze(1), norm_b.unsqueeze(1), norm_c.unsqueeze(1)),
                                dim=1
                            )
                            loss_unsup = self.contrast_criterion(
                                contrastive_logits,
                                temperature=tau1,
                                device=self.device
                            )
                            loss = loss_unsup
                        else:
                            # baseline unsup 3-view scheme
                            _, mlp_output_a = self.model(
                                unsup_text_feats,
                                torch.zeros_like(unsup_video_feats).to(self.device),
                                unsup_audio_feats,
                                mode='train-mm'
                            )
                            _, mlp_output_b = self.model(
                                unsup_text_feats,
                                unsup_video_feats,
                                torch.zeros_like(unsup_audio_feats).to(self.device),
                                mode='train-mm'
                            )
                            _, mlp_output_c = self.model(
                                unsup_text_feats,
                                unsup_video_feats,
                                unsup_audio_feats,
                                mode='train-mm'
                            )

                            norm_a = F.normalize(mlp_output_a)
                            norm_b = F.normalize(mlp_output_b)
                            norm_c = F.normalize(mlp_output_c)

                            contrastive_logits = torch.cat(
                                (norm_a.unsqueeze(1), norm_b.unsqueeze(1), norm_c.unsqueeze(1)),
                                dim=1
                            )
                            loss_unsup = self.contrast_criterion(
                                contrastive_logits,
                                temperature=args.train_temperature_unsup,
                                device=self.device
                            )
                            loss = loss_unsup

                        self.optimizer.zero_grad()
                        loss.backward()

                        if args.grad_clip != -1.0:
                            torch.nn.utils.clip_grad_norm_(
                                [p for p in self.model.parameters() if p.requires_grad],
                                args.grad_clip
                            )

                        tr_unsup_loss += loss.item()
                        nb_tr_steps += 1

                        self.optimizer.step()
                        self.scheduler.step()
                        torch.cuda.empty_cache()

                    step_unsup += 1

                tr_unsup_loss /= nb_tr_steps

            # log epoch-level anchor stats
            if self.anchor_use and seen_samples > 0:
                win_rates = (wins_counter / wins_counter.sum().clamp_min(1.0)).tolist()
                flip_rate = flips_counter / seen_samples
                # Compute entropy from average weights across the whole train set
                avg_weights = self.prev_weights_train.mean(dim=0)  # (3,)
                entropy = - (avg_weights * (avg_weights + 1e-12).log()).sum().item()
                self.logger.info(
                    f"Anchor stats (train) — epoch {epoch}: "
                    f"win_rates T/A/V = {win_rates}, "
                    f"flip_rate = {flip_rate:.4f}, "
                    f"H = {entropy:.3f}, "
                    f"tau_w = {self.tau_w:.3f}"
                )
                # Optional: print average weights vector for debug
                if getattr(args, 'anchor_debug', False):
                    self.logger.info(
                        f"[DEBUG] avg_weights over train = {avg_weights.tolist()}"
                    )
                self.anchor_stats_train['epoch'].append(epoch)
                self.anchor_stats_train['win_T'].append(win_rates[0])
                self.anchor_stats_train['win_A'].append(win_rates[1])
                self.anchor_stats_train['win_V'].append(win_rates[2])
                self.anchor_stats_train['flip_rate'].append(flip_rate)
                self.anchor_stats_train['entropy'].append(entropy)
                self.anchor_stats_train['tau_w'].append(self.tau_w)
                # Decay and clamp tau_w for next epoch
                self.tau_w = max(self.tau_w * self.tau_w_decay, self.tau_w_min)

        if args.save_model:
            save_model(self.model, args.model_output_path)

        # save train anchor stats
        if self.anchor_use and hasattr(self, 'anchor_stats_train') and len(self.anchor_stats_train['epoch']) > 0:
            out_dir = args.model_output_path
            os.makedirs(out_dir, exist_ok=True)
            csv_path = os.path.join(out_dir, 'anchor_stats_train.csv')
            pd.DataFrame(self.anchor_stats_train).to_csv(csv_path, index=False)

    # ----------------- TEST -----------------

    def _test(self, args):

        self.model.to(self.device)

        outputs = self._get_outputs(args, mode='test', return_feats=True)
        feats = outputs['feats']
        y_true = outputs['y_true']

        # IMPORTANT: KMeans uses full-fusion features (no anchor)
        km = KMeans(
            n_clusters=self.num_labels,
            n_jobs=-1,
            random_state=args.seed,
            init='k-means++'
        ).fit(feats)

        y_pred = km.labels_
        test_results = clustering_score(y_true, y_pred)

        self.logger.info("***** Test results *****")
        for key in sorted(test_results.keys()):
            self.logger.info("  %s = %s", key, str(test_results[key]))

        test_results['y_true'] = y_true
        test_results['y_pred'] = y_pred
        return test_results

    # ----------------- FEATURE EXTRACTION -----------------

    def _get_outputs(self, args, mode, return_feats=False, modality='tva'):

        if mode == 'test':
            dataloader = self.test_dataloader
        elif mode == 'train':
            dataloader = self.train_dataloader
        else:
            raise ValueError(f"Unknown mode: {mode}")

        self.model.eval()

        total_labels = torch.empty(0, dtype=torch.long).to(self.device)
        total_features = torch.empty((0, args.feat_dim)).to(self.device)
        total_logits = torch.empty((0, self.num_labels)).to(self.device)

        for batch in tqdm(dataloader, desc="Get Outputs"):

            text_feats = batch['text_feats'].to(self.device)
            video_feats = batch['video_feats'].to(self.device)
            audio_feats = batch['audio_feats'].to(self.device)
            label_ids = batch['label_ids'].to(self.device)

            with torch.set_grad_enabled(False):
                if modality == 'tva':
                    # IMPORTANT: always use full fusion "train-mm" for clustering/test.
                    features, _ = self.model(
                        text_feats, video_feats, audio_feats, mode='train-mm'
                    )
                elif modality == 't0a':
                    features, _ = self.model(
                        text_feats,
                        torch.zeros_like(video_feats).to(self.device),
                        audio_feats,
                        mode='train-mm'
                    )
                elif modality == 'tv0':
                    features, _ = self.model(
                        text_feats,
                        video_feats,
                        torch.zeros_like(audio_feats).to(self.device),
                        mode='train-mm'
                    )
                else:
                    raise ValueError(f"Unknown modality: {modality}")

                total_labels = torch.cat((total_labels, label_ids))
                total_features = torch.cat((total_features, features))

        feats = total_features.cpu().numpy()
        y_true = total_labels.cpu().numpy()

        if return_feats:
            outputs = {
                'y_true': y_true,
                'feats': feats
            }
        else:
            total_probs = F.softmax(total_logits.detach(), dim=1)
            total_maxprobs, total_preds = total_probs.max(dim=1)
            y_pred = total_preds.cpu().numpy()
            y_logits = total_logits.cpu().numpy()
            outputs = {
                'y_true': y_true,
                'y_pred': y_pred,
                'logits': y_logits,
                'feats': feats
            }

        return outputs

    # ----------------- PRETRAIN LOADING -----------------

    def load_pretrained_model(self, pretrained_model):

        pretrained_dict = pretrained_model.state_dict()
        mlp_params = [
            'method_model.mlp_head_train.2.weight',
            'method_model.mlp_head_train.2.bias',
            'method_model.classifier.weight',
            'method_model.classifier.bias'
        ]
        pretrained_dict = {k: v for k, v in pretrained_dict.items() if k not in mlp_params}
        self.model.load_state_dict(pretrained_dict, strict=False)
