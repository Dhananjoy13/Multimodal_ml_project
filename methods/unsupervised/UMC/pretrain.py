import torch
import torch.nn.functional as F
import os
import logging
import pandas as pd

from tqdm import trange, tqdm
from transformers import BertTokenizer
from losses import loss_map
from utils.functions import save_model, restore_model
from .utils import * #set_optimizer, view_generator, get_pseudo_dataloader

from backbones.base import freeze_bert_parameters

class PretrainUMCManager:
    
    def __init__(self, args, data, model):

        self.logger = logging.getLogger(args.logger_name)
        
        self.device, self.model = model.device, model.model
        if args.freeze_pretrain_bert_parameters:
            self.logger.info('Freeze all parameters but the last layer for efficiency')
            self.model = freeze_bert_parameters(self.model, args.multimodal_method)

        self.optimizer, self.scheduler = set_optimizer(args, self.model, args.lr_pre)

        self.train_outputs = data.train_outputs
        
        self.contrast_criterion = loss_map['SupConLoss']

        self.tokenizer = BertTokenizer.from_pretrained(args.pretrained_bert_model, do_lower_case=True)    
        self.generator = view_generator(self.tokenizer, args)

        # Adaptive anchoring state (pretrain phase)
        self.anchor_use = getattr(args, 'adaptive_anchor', False)
        if self.anchor_use:
            # Number of training samples
            self.train_size = len(self.train_outputs['text'])
            # Smoothed scores s_T, s_A, s_V for each sample
            self.scores = torch.zeros(self.train_size, 3, device=self.device)
            # Previous weights w^(t-1) per sample (start uniform)
            self.prev_weights = torch.full((self.train_size, 3), 1.0/3.0, device=self.device)
            # Previous hard anchor index per sample for flip tracking (-1 means none yet)
            self.prev_anchor = -torch.ones(self.train_size, dtype=torch.long, device=self.device)
            # Temperature for weights (τ_w), decay config
            self.tau_w = float(getattr(args, 'anchor_tau_w_start', 2.0))
            self.tau_w_decay = float(getattr(args, 'anchor_tau_w_decay', 0.99))
            # EMA coefficient (keep), floor for weights, flip penalty lambda
            self.ema_keep = float(getattr(args, 'anchor_ema', 0.9))
            self.anchor_floor = float(getattr(args, 'anchor_floor', 0.05))
            self.flip_penalty_lambda = float(getattr(args, 'flip_penalty_lambda', 0.01))

        if args.pretrain:
            
            self.logger.info('Pre-training start...')
            self._train(args)
            self.logger.info('Pre-training finished...')
            
        else:
            self.model = restore_model(self.model, os.path.join(args.model_output_path, 'pretrain'), self.device)
            
        self.model.to(torch.device('cpu'))
        torch.cuda.empty_cache()
        
    def _train(self, args):
        
        pseudo_data, pseudo_dataloader = get_pseudo_dataloader(args, self.train_outputs, mode='pretrain')

        # Stats container for plotting and CSV
        anchor_stats = {
            'epoch': [],
            'win_T': [], 'win_A': [], 'win_V': [],
            'flip_rate': [], 'entropy': [], 'tau_w': []
        }

        for epoch in trange(int(args.num_pretrain_epochs), desc="Epoch"):
            
            self.model.train()
            tr_loss, nb_tr_steps = 0, 0
            # Logging accumulators
            wins_counter = torch.zeros(3, device=self.device)
            flips_counter = 0
            entropy_accum = 0.0
            seen_samples = 0

            for batch in tqdm(pseudo_dataloader, desc = "Iteration"):
                
                text_feats = batch['text_feats'].to(self.device)
                video_feats = batch['video_feats'].to(self.device)
                audio_feats = batch['audio_feats'].to(self.device)
                sample_idx = batch.get('sample_idx', None)
                if sample_idx is not None:
                    sample_idx = sample_idx.to(self.device)
                
                with torch.set_grad_enabled(True):
                    if self.anchor_use:
                        # compute unimodal embeddings
                        text_u, audio_u, video_u = self.model(text_feats, video_feats, audio_feats, mode='unimodals')
                        # normalize
                        zT = F.normalize(text_u)
                        zA = F.normalize(audio_u)
                        zV = F.normalize(video_u)

                        # compute informativeness scores sT, sA, sV per sample
                        s_new = torch.stack((
                            F.cosine_similarity(zT, zA, dim=1) + F.cosine_similarity(zT, zV, dim=1),
                            F.cosine_similarity(zA, zT, dim=1) + F.cosine_similarity(zA, zV, dim=1),
                            F.cosine_similarity(zV, zT, dim=1) + F.cosine_similarity(zV, zA, dim=1)
                        ), dim=1)  # (batch,3)

                        # EMA smoothing of scores
                        if sample_idx is not None:
                            s_prev = self.scores.index_select(0, sample_idx).detach()
                            s_smooth = self.ema_keep * s_prev + (1.0 - self.ema_keep) * s_new
                            # save back (detach to avoid graph accumulation across batches)
                            self.scores.index_copy_(0, sample_idx, s_smooth.detach())
                        else:
                            s_smooth = s_new

                        # Warmup: equal weights for first few epochs, else compute soft weights from detached scores
                        warmup_epochs = int(getattr(args, 'anchor_warmup_epochs', 2))
                        if epoch < warmup_epochs:
                            weights = torch.full((text_feats.size(0), 3), 1.0/3.0, device=self.device)
                            weights_b = weights
                        else:
                            s_bar = s_smooth.detach()
                            w_unnorm = torch.exp(s_bar / self.tau_w)
                            w_unnorm = torch.maximum(w_unnorm, torch.full_like(w_unnorm, self.anchor_floor))
                            weights = w_unnorm / (w_unnorm.sum(dim=1, keepdim=True) + 1e-8)
                            # second view: add small noise to scores
                            eps = float(getattr(args, 'anchor_view_noise', 0.01))
                            if eps > 0:
                                noise = eps * torch.randn_like(s_bar)
                                w2 = torch.exp((s_bar + noise) / self.tau_w)
                                w2 = torch.maximum(w2, torch.full_like(w2, self.anchor_floor))
                                weights_b = w2 / (w2.sum(dim=1, keepdim=True) + 1e-8)
                            else:
                                weights_b = weights

                        # Flip penalty
                        flip_penalty = 0.0
                        if sample_idx is not None:
                            w_prev = self.prev_weights.index_select(0, sample_idx)
                            flip_penalty = self.flip_penalty_lambda * ((weights - w_prev) ** 2).sum(dim=1).mean()
                            # logging helpers
                            prev_anchor = self.prev_anchor.index_select(0, sample_idx)
                            cur_anchor = weights.argmax(dim=1)
                            flips_counter += (prev_anchor != -1) .logical_and(prev_anchor != cur_anchor).sum().item()
                            wins = torch.bincount(cur_anchor, minlength=3).to(self.device)
                            wins_counter[:3] += wins[:3]
                            # entropy
                            ent = - (weights * (weights.clamp_min(1e-8)).log()).sum(dim=1).mean()
                            entropy_accum += ent.item() * text_feats.size(0)
                            seen_samples += text_feats.size(0)
                            # persist current weights and anchors
                            self.prev_weights.index_copy_(0, sample_idx, weights.detach())
                            self.prev_anchor.index_copy_(0, sample_idx, cur_anchor.detach())

                        # build two views per sample by computing weighted fusion
                        features_a, mlp_output_a = self.model(text_feats, video_feats, audio_feats, mode='weighted-fusion', weights=weights)
                        _, mlp_output_b = self.model(text_feats, video_feats, audio_feats, mode='weighted-fusion', weights=weights_b)
                        # full modality view
                        mlp_output_c = self.model(text_feats, video_feats, audio_feats, mode='pretrain-mm')

                        norm_mlp_output_a = F.normalize(mlp_output_a)
                        norm_mlp_output_b = F.normalize(mlp_output_b)
                        norm_mlp_output_c = F.normalize(mlp_output_c)

                        contrastive_logits = torch.cat((norm_mlp_output_a.unsqueeze(1), norm_mlp_output_b.unsqueeze(1), norm_mlp_output_c.unsqueeze(1)), dim = 1)
                        # temperature: use dynamic only if enabled
                        if getattr(args, 'anchor_dynamic_tau', False):
                            max_w = weights.max(dim=1).values
                            tau1 = 0.05 + 0.15 * (1.0 - max_w.mean().item())
                        else:
                            tau1 = args.pretrain_temperature
                        loss_contrast_mm = self.contrast_criterion(contrastive_logits, temperature = tau1, device = self.device)
                        loss = loss_contrast_mm + (flip_penalty if isinstance(flip_penalty, torch.Tensor) else 0.0)

                    else:
                        mlp_output_a = self.model(text_feats, torch.zeros_like(video_feats).to(self.device), audio_feats, mode='pretrain-mm')
                        mlp_output_b = self.model(text_feats, video_feats, torch.zeros_like(audio_feats).to(self.device), mode='pretrain-mm')
                        mlp_output_c = self.model(text_feats, video_feats, audio_feats, mode='pretrain-mm')

                        norm_mlp_output_a = F.normalize(mlp_output_a)
                        norm_mlp_output_b = F.normalize(mlp_output_b)
                        norm_mlp_output_c = F.normalize(mlp_output_c)

                        contrastive_logits = torch.cat((norm_mlp_output_a.unsqueeze(1), norm_mlp_output_b.unsqueeze(1), norm_mlp_output_c.unsqueeze(1)), dim = 1)
                        loss_contrast_mm = self.contrast_criterion(contrastive_logits, temperature = args.pretrain_temperature, device = self.device)
                        loss = loss_contrast_mm
                    
                    self.optimizer.zero_grad()
                    loss.backward()
                    
                    if args.grad_clip != -1.0:
                        torch.nn.utils.clip_grad_value_([param for param in self.model.parameters() if param.requires_grad], args.grad_clip)

                    tr_loss += loss.item()
                    nb_tr_steps += 1

                    self.optimizer.step()
                    self.scheduler.step()
                    
            loss = tr_loss / max(1, nb_tr_steps)
            # epoch-level logging for adaptive metrics
            if self.anchor_use and seen_samples > 0:
                win_rates = (wins_counter / wins_counter.sum().clamp_min(1.0)).tolist()
                flip_rate = flips_counter / seen_samples
                entropy_mean = entropy_accum / seen_samples
                self.logger.info(f"Anchor stats (pretrain) — epoch {epoch+1}: win_rates T/A/V = {win_rates}, flip_rate = {flip_rate:.4f}, H = {entropy_mean:.3f}, tau_w = {self.tau_w:.3f}")
                # store stats
                anchor_stats['epoch'].append(epoch + 1)
                anchor_stats['win_T'].append(win_rates[0])
                anchor_stats['win_A'].append(win_rates[1])
                anchor_stats['win_V'].append(win_rates[2])
                anchor_stats['flip_rate'].append(flip_rate)
                anchor_stats['entropy'].append(entropy_mean)
                anchor_stats['tau_w'].append(self.tau_w)
                # decay tau_w
                self.tau_w *= self.tau_w_decay

            eval_results = {
                'train_loss': loss,
            }
            self.logger.info("***** Epoch: %s: Eval results *****", str(epoch + 1))
            for key in sorted(eval_results.keys()):
                self.logger.info("  %s = %s", key, str(eval_results[key]))

        if args.save_model:
            pretrained_model_dir = os.path.join(args.model_output_path, 'pretrain')
            if not os.path.exists(pretrained_model_dir):
                os.makedirs(pretrained_model_dir)
            save_model(self.model, pretrained_model_dir)

        # Save anchor stats CSV and plot if available
        if self.anchor_use and len(anchor_stats['epoch']) > 0:
            out_dir = os.path.join(args.model_output_path, 'pretrain')
            os.makedirs(out_dir, exist_ok=True)
            csv_path = os.path.join(out_dir, 'anchor_stats_pretrain.csv')
            pd.DataFrame(anchor_stats).to_csv(csv_path, index=False)
            try:
                import matplotlib.pyplot as plt
                fig, ax = plt.subplots(2, 2, figsize=(10, 7))
                ax[0,0].plot(anchor_stats['epoch'], anchor_stats['win_T'], label='T')
                ax[0,0].plot(anchor_stats['epoch'], anchor_stats['win_A'], label='A')
                ax[0,0].plot(anchor_stats['epoch'], anchor_stats['win_V'], label='V')
                ax[0,0].set_title('Win rates')
                ax[0,0].legend()
                ax[0,1].plot(anchor_stats['epoch'], anchor_stats['flip_rate'])
                ax[0,1].set_title('Flip rate')
                ax[1,0].plot(anchor_stats['epoch'], anchor_stats['entropy'])
                ax[1,0].set_title('Weight entropy')
                ax[1,1].plot(anchor_stats['epoch'], anchor_stats['tau_w'])
                ax[1,1].set_title('Tau_w')
                plt.tight_layout()
                fig_path = os.path.join(out_dir, 'anchor_stats_pretrain.png')
                plt.savefig(fig_path)
                plt.close(fig)
                self.logger.info(f"Saved pretrain anchor stats to {csv_path} and {fig_path}")
            except Exception as e:
                self.logger.info(f"Saved pretrain anchor stats CSV to {csv_path}. Plotting skipped: {e}")
