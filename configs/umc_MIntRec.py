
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
                # Lower batch sizes to reduce GPU memory pressure
                'pretrain_batch_size': 64,
                'train_batch_size': 64,
                'eval_batch_size': 64,
                'test_batch_size': 64,
                'num_pretrain_epochs': 100,
                'num_train_epochs': 100,
                'pretrain': [False],
                'aligned_method': 'ctc',
                'need_aligned': False,
                'text_feat_dim': 768,
                'video_feat_dim': 256,   # <-- change to 256 to match your swin_feats.pkl
                'audio_feat_dim': 768,
                'freeze_pretrain_bert_parameters': [True],
                'freeze_train_bert_parameters': [False],
                'pretrain_temperature': [0.2],
                # Slightly higher temps to avoid over-sharp collapse
                'train_temperature_sup': [0.5],
                'train_temperature_unsup': [0.5],
                'activation': 'tanh',
                'lr_pre': 2e-5,
                'lr': [3e-4],
                # Smaller delta -> more epochs for smoother clustering schedule
                'delta': [0.03],
                'thres': [0.1],
                'topk': [5],
                'weight_decay': 0.01,
                'feat_dim': 768,
                'hidden_size': 768,
                'grad_clip': -1.0,
                'warmup_proportion': 0.1,
                'hidden_dropout_prob': 0.1,
                'weight': 1.0,
                'loss_mode': 'rdrop',
                'base_dim': 256,
                'nheads': 8,
                'attn_dropout': 0.1,
                'relu_dropout': 0.1,
                'embed_dropout': 0.1,
                'res_dropout': 0.0,
                'attn_mask': True,
                'encoder_layers_1': 1,
                'fusion_act': 'tanh',
                # Adaptive anchoring defaults
                'adaptive_anchor': True,
                # Use learned weights at test, but make weights more decisive
                'anchor_test_equal_weights': False,
                'anchor_tau_w_start': 1.0,
                'anchor_tau_w_decay': 1.0,
                'anchor_ema': 0.8,
                'anchor_floor': 0.05,
                # Short warmup and a bit more view noise for diversity
                'anchor_warmup_epochs': 3,
                'anchor_view_noise': 0.03,
                # Explicit test-time tau override
                'anchor_tau_w_test': 1.0,
                # Lower flip penalty to avoid over-constraining early
                'flip_penalty_lambda': 0.01,
                # Keep dynamic tau off by default unless explicitly enabled
                'anchor_dynamic_tau': False,
            }
        else:
            print('Not Supported Multimodal Method')
            raise NotImplementedError
            
        return hyper_parameters
    
