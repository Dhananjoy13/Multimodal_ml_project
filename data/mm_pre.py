from torch.utils.data import Dataset
import torch
import numpy as np

__all__ = ['MMDataset']


    
class MMDataset(Dataset):

    def __init__(self, label_ids, text_data, video_data, audio_data, confidences=None):
        """Multimodal dataset wrapper.

        Args:
            label_ids (Tensor): (N, 1) labels or None.
            text_data (list): Token feature sequences.
            video_data (dict): {'feats': list/array, 'lengths': list}.
            audio_data (dict): {'feats': list/array, 'lengths': list}.
            confidences (array-like, optional): Per-sample confidence weights.
        """
        self.label_ids = label_ids
        self.text_data = text_data
        self.video_data = video_data
        self.audio_data = audio_data
        self.confidences = confidences
        self.size = len(self.text_data)

    def __len__(self):
        return self.size

    def __getitem__(self, index):

       
        sample = {
            'text_feats': torch.tensor(self.text_data[index]),
            'video_feats': torch.tensor(np.array(self.video_data['feats'][index])),
            'video_lengths': torch.tensor(np.array(self.video_data['lengths'][index])),
            'audio_feats': torch.tensor(np.array(self.audio_data['feats'][index])),
            'audio_lengths': torch.tensor(np.array(self.audio_data['lengths'][index]))
        } 
        if self.label_ids is not None:
            sample['label_ids'] = torch.tensor(self.label_ids[index])
        if self.confidences is not None:
            # Ensure float tensor for weighting
            sample['confidences'] = torch.as_tensor(self.confidences[index], dtype=torch.float32)

        return sample
