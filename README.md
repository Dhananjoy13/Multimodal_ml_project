
# Unsupervised Multimodal Clustering for Semantics Discovery in Multimodal Utterances

The first unsupervised multimodal clustering method for multimodal semantics discovery. 

## Introduction

This repository contains the official PyTorch implementation of the research paper [Unsupervised Multimodal Clustering for Semantics Discovery in Multimodal Utterances](https://arxiv.org/abs/2405.12775) (Accepted by ACL 2024 Main Conference, Long Paper). 

## Dependencies 

We use anaconda to create python environment and install required libraries: 
```
conda create --name umc python=3.8

pip install torch==1.8.1+cu111 torchvision==0.9.1+cu111 torchaudio==0.8.1 -f https://download.pytorch.org/whl/torch_stable.html

pip install -r requirements.txt
```

## Datasets

### Datasets
- MIntRec: The first multimodal intent recognition dataset ([Paper](https://dl.acm.org/doi/10.1145/3503161.3547906), [Resource](https://github.com/thuiar/MIntRec))
- MELD-DA: A multimodal multi-party dataset for emotion recognition in conversation ([Paper](https://aclanthology.org/P19-1050/), [Resource](https://github.com/declare-lab/MELD))
- IEMOCAP-DA: The Interactive Emotional Dyadic Motion Capture database  ([Paper](https://link.springer.com/article/10.1007/s10579-008-9076-6), [Resource](https://sail.usc.edu/iemocap/))

For MELD-DA and IEMOCAP-DA, we use the well-annotated dialogue act (DA) labels from the EMOTyDA dataset ([Paper](https://aclanthology.org/2020.acl-main.402/), [Resource](https://github.com/sahatulika15/EMOTyDA))

## Features Preparation

You can download the  multimodal features from [Baidu Cloud](https://pan.baidu.com/s/1BE5TI7fyGjoEzvrD_cLXKQ?pwd=swqe) (code: swqe) or [Google Disk](https://drive.google.com/drive/folders/1UiSqfOD3iWNS44PK3at9M0-d-Kwdjnri?usp=sharing).

An example of the data structure of one dataset is as follows:  
```
Datasets/
├── MIntRec/
│ ├── train.tsv
│ ├── dev.tsv
│ ├── test.tsv
│ ├── video_data/
│ │ └── swin_feats.pkl
│ └── audio_data/
│ │ └── wavlm_feats.pkl
├── MELD-DA/
│ ├──..
├── IEMOCAP-DA/
│ ├──...
```
The pre-trained bert model can be downloaded from [Baidu Cloud](https://pan.baidu.com/s/1k1zxK4xh0UyPhOU_-oPlow) with code: v8tk. 

## Models

In this work, we propose UMC, a novel unsupervised multimodal clustering method. It introduces (1) a unique approach to contructing augmentation views for multimodal data, (2) an innovative strategy to dynamically select high-quality samples as guidance for representation learning, (3) a combined learning approach to use both high- and low-quality samples to learn friendly representations conducive to clustering. The model architecture is as follows:  

![Framework](figs/framework.png "Framework")

The high-quality sampling strategy is illustrated as follows:  

![Sampling](figs/sampling.png "Sampling")

## Usage 

Clone the repository: 
```
git clone git@github.com:thuiar/UMC.git
```

Run the experiments by: 
```
sh examples/run_umc.sh
```

## Quick start from Pretrain
**The following example demonstrates a complete quickstart process using the MIntRec dataset.**

Step 1 : Download the dataset and pre-trained BERT model using the provided method, and place them in the `UMC/` directory.

Step 2 : Modify the parameters in `configs/umc_MIntRec.py` to include the pre-training process.
```
'pretrain': [True],
```
Step 3 :You can modify the parameters in the examples/run_umc.sh file to suit your needs as follows:
```
--data_path 'Datasets' \  # Change dataset address/path

--train \  # Include the training process

--save_model \  # Specify to save the model

--output_path "outputs"  # Store both pre-trained and final models
```
Step 4 :Run the experiments by: 
```
sh examples/run_umc.sh
```

|                | Methods               | ACC   | ARI   | NMI   | FMI   | Avg       |
| -------------- | --------------------- | ----- | ----- | ----- | ----- | --------- |
| **MIntRec**    | Original UMC          | 43.73 | 24.67 | 49.26 | 29.39 | 36.26     |
|                | Cosine Anchor         | 40.22 | 20.93 | 46.43 | 25.85 | 33.36     |
|                | Centroid Anchor       | 16.36 | 1.12  | 16.18 | 9.98  | 10.91     |
|                | Softmax Anchor (ours) | 44.04 | 25.56 | 49.89 | 30.22 | **37.43** |
|                | HDBSCAN               | 17.53 | 0.54  | 12.19 | 20.92 | 12.79     |
|                | UMAP + KMeans         | 45.47 | 21.65 | 41.57 | 26.48 | 33.29     |
| **MELD-DA**    | Original UMC          | 23.22 | 20.59 | 35.31 | 33.88 | 28.25     |
|                | Softmax Anchor (ours) | 23.57 | 21.65 | 35.97 | 32.97 | **28.04** |
| **IEMOCAP-DA** | Original UMC          | 24.16 | 20.31 | 33.87 | 32.49 | 27.71     |
|                | Softmax Anchor (ours) | 24.56 | 20.46 | 33.49 | 32.42 | **27.73** |


## Citations

If you are insterested in this work, and want to use the codes or results in this repository, please **star** this repository and **cite** the following works:
```
@inproceedings{zhang-etal-2024-unsupervised,
    title = "Unsupervised Multimodal Clustering for Semantics Discovery in Multimodal Utterances",
    author = "Zhang, Hanlei  and Xu, Hua  and Long, Fei  and Wang, Xin  and Gao, Kai",
    booktitle = "Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics",
    year = "2024",
    doi = "10.18653/v1/2024.acl-long.2",
    pages = "18--35"
}
```
```
@inproceedings{10.1145/3503161.3547906,
    author = {Zhang, Hanlei and Xu, Hua and Wang, Xin and Zhou, Qianrui and Zhao, Shaojie and Teng, Jiayan},
    title = {MIntRec: A New Dataset for Multimodal Intent Recognition},
    year = {2022},
    doi = {10.1145/3503161.3547906},
    booktitle = {Proceedings of the 30th ACM International Conference on Multimedia},
    pages = {1688–1697},
    numpages = {10},
}
```
