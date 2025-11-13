import torch
import torch.nn.functional as F
from losses import loss_map
from ..SubNets.FeatureNets import BERTEncoder, SubNet, RoBERTaEncoder, AuViSubNet
from ..SubNets.transformers_encoder.transformer import TransformerEncoder
from .sampler import ConvexSampler
from torch import nn
from ..SubNets.AlignNets import AlignSubNet
class GatedFusion(nn.Module):
    """Soft fusion module with learned gating for three modalities."""
    def __init__(self, input_dim: int, hidden_dim: int, activation: str = 'relu', dropout: float = 0.1):
        super(GatedFusion, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        if str(activation).lower() == 'gelu':
            self.act = nn.GELU()
        elif str(activation).lower() == 'tanh':
            self.act = nn.Tanh()
        else:
            self.act = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, 3)

    def forward(self, text_feat, audio_feat, video_feat):
        combined = torch.cat((text_feat, audio_feat, video_feat), dim=1)
        x = self.act(self.fc1(combined))
        x = self.dropout(x)
        gating_logits = self.fc2(x)
        gating_weights = F.softmax(gating_logits, dim=1)
        fused_feat = (
            gating_weights[:, 0:1] * text_feat
            + gating_weights[:, 1:2] * audio_feat
            + gating_weights[:, 2:3] * video_feat
        )
        return fused_feat

activation_map = {'relu': nn.ReLU(), 'tanh': nn.Tanh()}
__all__ = ['umc']

class UMC(nn.Module):
    
    def __init__(self, args):

        super(UMC, self).__init__()

        self.t_dim = 768
        self.a_dim = 768
        self.v_dim = 256
        
        self.args = args
        base_dim = args.base_dim
        
        self.num_heads = args.nheads
        self.attn_dropout = args.attn_dropout

        self.relu_dropout = args.relu_dropout
        self.embed_dropout = args.embed_dropout
        self.res_dropout = args.res_dropout
        self.attn_mask = args.attn_mask
        
        self.text_embedding = BERTEncoder(args)
        
        self.text_layer = nn.Linear(args.text_feat_dim, base_dim)
        self.video_layer = nn.Linear(args.video_feat_dim, base_dim)
        self.audio_layer = nn.Linear(args.audio_feat_dim, base_dim)
         
        self.v_encoder = self.get_transformer_encoder(base_dim, args.encoder_layers_1)
        self.a_encoder = self.get_transformer_encoder(base_dim, args.encoder_layers_1)
        
        self.shared_embedding_layer = nn.Sequential(
            nn.GELU(),
            nn.Dropout(args.hidden_dropout_prob),
            nn.Linear(base_dim, base_dim),
        )

        # Replace simple linear fusion with a gated fusion layer that learns
        # per-modality soft weights. This improves robustness when modalities
        # have varying quality.
        self.fusion_layer = GatedFusion(
            input_dim=3 * base_dim,
            hidden_dim=base_dim,
            activation=getattr(args, 'fusion_act', 'relu'),
            dropout=args.hidden_dropout_prob,
        )

    def get_transformer_encoder(self, embed_dim, layers):
        return TransformerEncoder(embed_dim=embed_dim,
                                  num_heads=self.num_heads,
                                  layers=layers,
                                  attn_dropout=self.attn_dropout,
                                  relu_dropout=self.relu_dropout,
                                  res_dropout=self.res_dropout,
                                  embed_dropout=self.embed_dropout,
                                  attn_mask=self.attn_mask)  
           
    def forward(self, text_feats, video_feats, audio_feats, mode = None): 

        video = video_feats.float()
        audio = audio_feats.float()
        text = self.text_embedding(text_feats) 

        video = self.video_layer(video)
        video = video.permute(1, 0, 2)
        video = self.v_encoder(video)[-1]
        
        audio = self.audio_layer(audio)
        audio = audio.permute(1, 0, 2)
        audio = self.a_encoder(audio)[-1] 
        
        text = text[:, 0]
        text = self.text_layer(text)

        # Compute fused representation via gated fusion
        fused_features = self.fusion_layer(text, audio, video)

        # Return unimodal embeddings when explicitly requested
        if mode in ('mods', 'return_mods'):
            return text, audio, video

        # Return only the fused features when requested
        if mode == 'features':
            return fused_features

        # Default: return fused features
        return fused_features
        