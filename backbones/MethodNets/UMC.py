import torch
import torch.nn as nn

class UMCModel(nn.Module):

    def __init__(self, args, backbone):

        super(UMCModel, self).__init__()
        self.backbone = backbone
        activation_map = {'relu': nn.ReLU(), 'tanh': nn.Tanh()}
        args.feat_dim = args.base_dim
        self.activation = activation_map[args.activation]
        self.dropout = nn.Dropout(args.hidden_dropout_prob)

        self.mlp_head = nn.Sequential(
            nn.ReLU(),
            nn.Dropout(args.hidden_dropout_prob),
            nn.Linear(args.base_dim, args.base_dim), 
        )
        

    def forward(self, text, video, audio, mode='train', **kwargs):
        
        if mode == 'pretrain-mm':
            features = self.backbone(text, video, audio, mode='features')
            mlp_output = self.mlp_head(features)
            return mlp_output

        elif mode == 'train-mm':
            features = self.backbone(text, video, audio, mode='features')
            mlp_output = self.mlp_head(features)

            return features, mlp_output
        
        # return unimodal embeddings (text, audio, video)
        elif mode == 'unimodals':
            text_u, audio_u, video_u = self.backbone(text, video, audio, mode='unimodals')
            return text_u, audio_u, video_u

        # weighted fusion given modality weights w = (wT, wA, wV)
        elif mode == 'weighted-fusion':
            # expects an extra kwarg 'weights' as a tensor of shape (batch, 3)
            weights = None
            if 'weights' in kwargs:
                weights = kwargs['weights']
            else:
                raise ValueError("weighted-fusion mode requires 'weights' kwarg of shape (batch,3)")
            text_u, audio_u, video_u = self.backbone(text, video, audio, mode='unimodals')
            # L2-normalize unimodal embeddings
            text_u = nn.functional.normalize(text_u, dim=1)
            audio_u = nn.functional.normalize(audio_u, dim=1)
            video_u = nn.functional.normalize(video_u, dim=1)
            # weights: (batch, 3), embeddings: (batch, dim)
            wT = weights[:, 0].unsqueeze(1)
            wA = weights[:, 1].unsqueeze(1)
            wV = weights[:, 2].unsqueeze(1)
            # Build fused feature via backbone fusion layer F on concatenated weighted unimodals
            fused_in = torch.cat((wT * text_u, wA * audio_u, wV * video_u), dim=1)
            features = self.backbone.fusion_layer(fused_in)
            mlp_output = self.mlp_head(features)
            return features, mlp_output
                
                