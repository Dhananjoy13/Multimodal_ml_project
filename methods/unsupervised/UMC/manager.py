import torch
import torch.nn.functional as F
import numpy as np
import logging
import os
import time 
import copy

from sklearn.cluster import KMeans
from tqdm import trange, tqdm
from losses import loss_map
from utils.functions import save_model, restore_model, set_torch_seed
from transformers import BertTokenizer

from backbones.base import freeze_bert_parameters
from sklearn.neighbors import NearestNeighbors, KDTree
from utils.neighbor_dataset import NeighborsDataset
from torch.utils.data import DataLoader

from utils.metrics import clustering_score
from .pretrain import PretrainUMCManager

from data.utils import get_dataloader
from .utils import *

class UMCManager:
    
    def __init__(self, args, data, model):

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

        self.tokenizer = BertTokenizer.from_pretrained(args.pretrained_bert_model, do_lower_case=True)    
        self.generator = view_generator(self.tokenizer, args)
        self.centroids = None

        if args.pretrain:
            self.pretrained_model = pretrain_manager.model

            self.num_labels = args.num_labels
            self.load_pretrained_model(self.pretrained_model)
            
        else:
            self.num_labels = args.num_labels
            self.pretrained_model = restore_model(pretrain_manager.model, os.path.join(args.model_output_path, 'pretrain'), self.device)   
            
        if args.train:
            args.num_train_epochs = (1 - args.thres) / args.delta
            self.optimizer, self.scheduler = set_optimizer(args, self.model, args.lr)

            if args.freeze_train_bert_parameters:
                self.logger.info('Freeze all parameters but the last layer for efficiency')
                self.model = freeze_bert_parameters(self.model, args.multimodal_method)
            
            self.load_pretrained_model(self.pretrained_model)
        else:
            self.model = restore_model(self.model, args.model_output_path, self.device)   

    def clustering(self, args, init = 'k-means++', threshold = 0.25):
        
        outputs = self._get_outputs(args, mode = 'train', return_feats = True)
        feats = outputs['feats']
        y_true = outputs['y_true']
        
        if init == 'k-means++':
            
            self.logger.info('Initializing centroids with K-means++...')
            start = time.time()
            km = KMeans(n_clusters = self.num_labels, n_jobs = -1, random_state=args.seed, init = 'k-means++').fit(feats) 
            
            km_centroids, assign_labels = km.cluster_centers_, km.labels_
            end = time.time()
            self.logger.info('K-means++ used %s s', round(end - start, 2))   
            
        elif init == 'centers':
            
            start = time.time()
            km = KMeans(n_clusters = self.num_labels, n_jobs = -1, random_state=args.seed, init = self.centroids).fit(feats)
            km_centroids, assign_labels = km.cluster_centers_, km.labels_ 
            end = time.time()
            self.logger.info('K-means used %s s', round(end - start, 2))

        self.centroids = km_centroids

        select_ids = []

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
                    nbrs = NearestNeighbors(n_neighbors=k+1, algorithm='auto').fit(cluster_samples)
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
                    nearest_neighbor_distances = np.array([tmp_feats[i] - tmp_feats[ind[i, 1]] for i in range(len(tmp_feats))])
                    tmp_eval_score = np.mean(np.linalg.norm(nearest_neighbor_distances, axis=1))

                    if tmp_eval_score > best_eval_score:
               
                        best_eval_score = tmp_eval_score
                        best_k_cand = k_cand
                        best_sorted_indices = sorted_indices

                select_indices = best_sorted_indices[-cutoff:]
                select_pos = [pos[i] for i in select_indices] 
                select_ids.extend(select_pos)
        

        return np.array(assign_labels), select_ids, feats
                  
    def _train(self, args): 
        
        self.model.to(self.device)
        # Diagnostics: count total and trainable parameters
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        self.logger.info(f"Parameter diagnostics: trainable={trainable_params} / total={total_params} ({trainable_params/total_params:.2%})")
        # List first few frozen BERT params (if any) for quick verification
        frozen_examples = []
        for name, p in self.model.named_parameters():
            if not p.requires_grad and 'bert' in name:
                frozen_examples.append(name)
                if len(frozen_examples) >= 5:
                    break
        if frozen_examples:
            self.logger.info("Sample frozen BERT params: " + "; ".join(frozen_examples))
        else:
            self.logger.info("No frozen BERT parameters detected (good for full fine-tuning).")
        
        for epoch in trange(int(args.num_train_epochs), desc='Epoch'):

            threshold = args.thres + args.delta * epoch

            init_mechanism = 'k-means++' if epoch == 0 else 'centers'
            pseudo_labels, select_ids, feats = self.clustering(args, init = init_mechanism, threshold = threshold)

            if epoch > 0:
                self.logger.info("***** Epoch: %s *****", str(epoch))
                self.logger.info('Supervised Training Loss: %f', np.round(tr_sup_loss, 5))
                if len(non_select_ids) != 0:
                    self.logger.info('Unsupervised Training Loss: %f', np.round(tr_unsup_loss, 5))

            self.train_outputs['label_ids'] = pseudo_labels
            self.train_outputs['select_ids'] = select_ids
            
            _, pseudo_sup_train_dataloader = get_pseudo_dataloader(args=args, \
                train_outputs=self.train_outputs, mode='pretrain')
            
            
            self.model.train()
            tr_sup_loss = 0
            nb_tr_examples, nb_tr_steps = 0, 0
            
            
            epoch_grad_norm_sum = 0.0
            epoch_grad_norm_steps = 0
            for batch_sup in tqdm(pseudo_sup_train_dataloader, desc='Iteration'):

                text_feats = batch_sup['text_feats'].to(self.device)
                video_feats = batch_sup['video_feats'].to(self.device)
                audio_feats = batch_sup['audio_feats'].to(self.device)

                label_ids = batch_sup['label_ids'].to(self.device)

                with torch.set_grad_enabled(True):
                    # Obtain unimodal embeddings from the backbone.  The UMC
                    # backbone now supports returning each modality's features
                    # directly.  These features are used to construct the
                    # centroid anchor and to compute projection outputs.
                    text_emb, audio_emb, video_emb = self.model.backbone(
                        text_feats,
                        video_feats,
                        audio_feats,
                        mode='return_mods',
                    )

                    # Compute the centroid anchor as the mean of all three
                    # modality embeddings.  This anchor aggregates the
                    # information across modalities and serves as a unified
                    # representation for the sample.
                    anchor_emb = (text_emb + audio_emb + video_emb) / 3.0

                    # Apply the shared MLP head to each modality and the
                    # anchor.  This yields projection vectors used for the
                    # supervised contrastive loss.  The same head is reused
                    # across all views.
                    mlp_text = self.model.mlp_head(text_emb)
                    mlp_audio = self.model.mlp_head(audio_emb)
                    mlp_video = self.model.mlp_head(video_emb)
                    mlp_anchor = self.model.mlp_head(anchor_emb)

                    # Normalize each projection to unit norm along the hidden
                    # dimension.  This ensures that the dot products used by
                    # the contrastive loss correspond to cosine similarities.
                    norm_text = F.normalize(mlp_text, dim=-1)
                    norm_audio = F.normalize(mlp_audio, dim=-1)
                    norm_video = F.normalize(mlp_video, dim=-1)
                    norm_anchor = F.normalize(mlp_anchor, dim=-1)

                    # Stack the normalized projections into a tensor of shape
                    # [batch_size, 4, hidden_dim].  Views correspond to
                    # (text, audio, video, anchor).  The supervised contrastive
                    # loss will treat all views from the same sample as
                    # positives and use provided labels to define
                    # cross-sample positives.
                    contrastive_logits = torch.stack(
                        (norm_text, norm_audio, norm_video, norm_anchor),
                        dim=1,
                    )

                    # Compute the supervised contrastive loss with provided
                    # pseudo-labels.  Temperature controls the sharpness of
                    # similarity distributions.
                    loss_sup = self.contrast_criterion(
                        contrastive_logits,
                        labels=label_ids,
                        temperature=args.train_temperature_sup,
                        device=self.device,
                    )

                    loss = loss_sup

                    self.optimizer.zero_grad()
                    loss.backward()

                    # Gradient norm (global) for diagnostics without clipping side-effects
                    grad_norm = 0.0
                    for param in self.model.parameters():
                        if param.requires_grad and param.grad is not None:
                            grad_norm += param.grad.data.norm(2).item() ** 2
                    grad_norm = grad_norm ** 0.5
                    epoch_grad_norm_sum += grad_norm
                    epoch_grad_norm_steps += 1

                    if args.grad_clip != -1.0:
                        torch.nn.utils.clip_grad_value_(
                            [param for param in self.model.parameters() if param.requires_grad],
                            args.grad_clip,
                        )

                    tr_sup_loss += loss.item()
                    nb_tr_steps += 1

                    self.optimizer.step()
                    self.scheduler.step()

                    torch.cuda.empty_cache()


            tr_sup_loss /= nb_tr_steps

            non_select_ids = [i for i in range(len(pseudo_labels)) if i not in select_ids]
            unsup_pseudo_labels = pseudo_labels[non_select_ids]

            if len(non_select_ids) != 0:

                self.train_outputs['select_ids'] = non_select_ids
                _, pseudo_unsup_train_dataloader = get_pseudo_dataloader(args=args, \
                    train_outputs=self.train_outputs, mode='pretrain')

                tr_unsup_loss = 0
                nb_tr_examples, nb_tr_steps = 0, 0
                
                for batch_unsup in tqdm(pseudo_unsup_train_dataloader, desc='Iteration'):

                    unsup_text_feats = batch_unsup['text_feats'].to(self.device)
                    unsup_video_feats = batch_unsup['video_feats'].to(self.device)
                    unsup_audio_feats = batch_unsup['audio_feats'].to(self.device)

                    with torch.set_grad_enabled(True):

                        # Unsupervised contrastive learning on low-quality samples
                        # uses the same centroid-based view construction as
                        # pretraining and supervised training.  Without labels,
                        # SupConLoss will treat all views from the same
                        # sample as positives and all other samples as negatives.
                        text_emb, audio_emb, video_emb = self.model.backbone(
                            unsup_text_feats,
                            unsup_video_feats,
                            unsup_audio_feats,
                            mode='return_mods',
                        )

                        anchor_emb = (text_emb + audio_emb + video_emb) / 3.0

                        mlp_text = self.model.mlp_head(text_emb)
                        mlp_audio = self.model.mlp_head(audio_emb)
                        mlp_video = self.model.mlp_head(video_emb)
                        mlp_anchor = self.model.mlp_head(anchor_emb)

                        norm_text = F.normalize(mlp_text, dim=-1)
                        norm_audio = F.normalize(mlp_audio, dim=-1)
                        norm_video = F.normalize(mlp_video, dim=-1)
                        norm_anchor = F.normalize(mlp_anchor, dim=-1)

                        contrastive_logits = torch.stack(
                            (norm_text, norm_audio, norm_video, norm_anchor),
                            dim=1,
                        )

                        loss_unsup = self.contrast_criterion(
                            contrastive_logits,
                            temperature=args.train_temperature_unsup,
                            device=self.device,
                        )

                        loss = loss_unsup

                        self.optimizer.zero_grad()
                        loss.backward()
                        # Track grad norm during unsupervised phase as well
                        grad_norm = 0.0
                        for param in self.model.parameters():
                            if param.requires_grad and param.grad is not None:
                                grad_norm += param.grad.data.norm(2).item() ** 2
                        grad_norm = grad_norm ** 0.5
                        epoch_grad_norm_sum += grad_norm
                        epoch_grad_norm_steps += 1

                        if args.grad_clip != -1.0:
                            torch.nn.utils.clip_grad_value_(
                                [param for param in self.model.parameters() if param.requires_grad],
                                args.grad_clip,
                            )

                        tr_unsup_loss += loss.item()
                        nb_tr_steps += 1

                        self.optimizer.step()
                        self.scheduler.step()

                        torch.cuda.empty_cache()
                
                tr_unsup_loss /= nb_tr_steps
            else:
                tr_unsup_loss = float('nan')

            # Average gradient norm for the epoch
            avg_grad_norm = epoch_grad_norm_sum / max(epoch_grad_norm_steps, 1)

            current_lr = self.scheduler.get_last_lr()[0] if hasattr(self.scheduler, 'get_last_lr') else args.lr
            self.logger.info(f"Epoch {epoch} summary: LR={current_lr:.6g} SupLoss={tr_sup_loss:.5f} UnsupLoss={tr_unsup_loss if not np.isnan(tr_unsup_loss) else 'NA'} AvgGradNorm={avg_grad_norm:.4f}")

            # Detect parameters that never received gradients (possible dead layers)
            no_grad_params = [name for name, p in self.model.named_parameters() if p.requires_grad and p.grad is None]
            if no_grad_params:
                self.logger.warning(f"Epoch {epoch}: {len(no_grad_params)} trainable parameters without gradients. Example: {no_grad_params[:5]}")

        if args.save_model:
            save_model(self.model, args.model_output_path)

    def _test(self, args):
        
        self.model.to(self.device)

        outputs = self._get_outputs(args, mode = 'test', return_feats = True)
        feats = outputs['feats']
        y_true = outputs['y_true']

        km = KMeans(n_clusters = self.num_labels, n_jobs = -1, random_state=args.seed, \
                    init = 'k-means++').fit(feats) 
       
        y_pred = km.labels_
        
        test_results = clustering_score(y_true, y_pred)

        self.logger.info("***** Test results *****")
        
        for key in sorted(test_results.keys()):
            self.logger.info("  %s = %s", key, str(test_results[key]))

        test_results['y_true'] = y_true
        test_results['y_pred'] = y_pred

        return test_results

    def _get_outputs(self, args, mode, return_feats = False, modality = 'tva'):
        
        if mode == 'test':
   
            dataloader = self.test_dataloader
        elif mode == 'train':
            dataloader = self.train_dataloader

        self.model.eval()

        total_labels = torch.empty(0,dtype=torch.long).to(self.device)
        total_preds = torch.empty(0,dtype=torch.long).to(self.device)
        
        total_features = torch.empty((0, args.feat_dim)).to(self.device)
        total_logits = torch.empty((0, self.num_labels)).to(self.device)
        
        for batch in tqdm(dataloader, desc="Get Outputs"):

            text_feats = batch['text_feats'].to(self.device)
            video_feats = batch['video_feats'].to(self.device)
            audio_feats = batch['audio_feats'].to(self.device)
            label_ids = batch['label_ids'].to(self.device)

            with torch.set_grad_enabled(False):
                # Compute per-modality embeddings and centroid anchor. Prefer
                # returning unimodal features; if unavailable, fallback to
                # fused features to avoid None returns.
                res = self.model.backbone(
                    text_feats,
                    video_feats,
                    audio_feats,
                    mode='return_mods',
                )

                if isinstance(res, (tuple, list)) and len(res) == 3:
                    text_emb, audio_emb, video_emb = res
                    features = (text_emb + audio_emb + video_emb) / 3.0
                elif torch.is_tensor(res):
                    features = res
                else:
                    # Final fallback: explicitly request fused features
                    fused = self.model.backbone(
                        text_feats,
                        video_feats,
                        audio_feats,
                        mode='features',
                    )
                    if not torch.is_tensor(fused):
                        raise RuntimeError(f"Backbone returned unexpected type: {type(res)} and fallback: {type(fused)}")
                    features = fused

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
            total_maxprobs, total_preds = total_probs.max(dim = 1)
            y_pred = total_preds.cpu().numpy()
            
            y_logits = total_logits.cpu().numpy()
            
            outputs = {
                'y_true': y_true,
                'y_pred': y_pred,
                'logits': y_logits,
                'feats': feats
            }

        return outputs

    def load_pretrained_model(self, pretrained_model):
        
        pretrained_dict = pretrained_model.state_dict()
        mlp_params = ['method_model.mlp_head_train.2.weight', 'method_model.mlp_head_train.2.bias', 'method_model.classifier.weight', 'method_model.classifier.bias']
  
        pretrained_dict =  {k: v for k, v in pretrained_dict.items() if k not in mlp_params}
        self.model.load_state_dict(pretrained_dict, strict=False)