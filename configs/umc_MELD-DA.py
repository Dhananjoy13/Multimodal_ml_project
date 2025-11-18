
class Param():
    
    def __init__(self, args):

        self.hyper_param = self._get_hyper_parameters(args)

    def _get_hyper_parameters(self, args):
        """
        Args:
            num_train_epochs (int): The number of training epochs.
            num_labels (autofill): The output dimension.
            max_seq_length (autofill): The maximum total input sequence length after tokenization. Sequences longer than this will be truncated, sequences shorter will be padded.
            freeze_backbone_parameters (binary): Whether to freeze all parameters but the last layer.
            feat_dim (int): The feature dimension.
            warmup_proportion (float): The warmup ratio for learning rate.
            activation (str): The activation function of the hidden layer (support 'relu' and 'tanh').
            train_batch_size (int): The batch size for training.
            eval_batch_size (int): The batch size for evaluation. 
            test_batch_size (int): The batch size for testing.
            wait_patient (int): Patient steps for Early Stop.
        """
        if args.multimodal_method == 'umc':
            hyper_parameters = {
                'pretrained_bert_model': 'bert-base-uncased',
                'pretrain_batch_size': 128,
                'train_batch_size': 128,
                'eval_batch_size': 128,
                'test_batch_size': 128,
                'num_pretrain_epochs': [100],
                'num_train_epochs': [100],
                'pretrain': [True],
                'aligned_method': 'ctc',
                'need_aligned': False,
                # Explicit feature dims for MELD-DA
                # NOTE: Adjusted video_feat_dim from 256 -> 1024 to match actual swin_feats.pkl tensor shape
                #       Runtime error: mat1 and mat2 shapes cannot be multiplied (32000x1024 and 256x256)
                #       indicates incoming per-frame video feature dim = 1024, while Linear expected 256.
                'text_feat_dim': 768,
                'video_feat_dim': 1024,
                'audio_feat_dim': 768,
                'freeze_pretrain_bert_parameters': True,
                'freeze_train_bert_parameters': True,
                'pretrain_temperature': [0.2],
                # Temperature divides logits in SupCon; very large values flatten signals
                # Use values aligned with MIntRec for stability
                'train_temperature_sup': [1.4],
                'train_temperature_unsup': [1.0],
                'activation': 'tanh',
                'lr_pre': [2e-5],
                'lr': [2e-4],
                # Confidence threshold schedule (softened)
                'delta': [0.02],
                'thres': [0.05],
                'topk': [5],
                'weight_decay': 0.01,
                'feat_dim': 768,
                'hidden_size': 768,
                'grad_clip': [-1.0],
                'warmup_proportion': 0.1,
                'hidden_dropout_prob': 0.1,
                'weight': 1.0,
                'loss_mode': 'rdrop',
                'base_dim': [256],
                'nheads': 8,
                'attn_dropout': 0.1,
                'relu_dropout': 0.1,
                'embed_dropout': 0.1,
                'res_dropout': 0.0,
                'attn_mask': True,
                'encoder_layers_1': 1,
                'fusion_act': 'tanh',
                # UMAP hyperparameters for clustering dimensionality reduction
                'umap_n_neighbors': 50,
                'umap_min_dist': 0.1,
                'umap_n_components': 32,
                'umap_metric': 'cosine',
                # Confidence control
                'max_conf_threshold': 0.2,
                'hq_min_ratio': 0.10,
                'hq_min_abs': 100,
                # Align test clustering with train
                'use_umap_in_test': True,
            }
        else:
            print('Not Supported Multimodal Method')
            raise NotImplementedError
            
        return hyper_parameters
    