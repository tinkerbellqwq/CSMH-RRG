import json
import os
import torch
import numpy as np

from torch.utils.data import Dataset

from PIL import Image
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None

from .utils import my_pre_caption

CONDITIONS = [
    'enlarged cardiomediastinum',
    'cardiomegaly',
    'lung opacity',
    'lung lesion',
    'edema',
    'consolidation',
    'pneumonia',
    'atelectasis',
    'pneumothorax',
    'pleural effusion',
    'pleural other',
    'fracture',
    'support devices',
    'no finding',
]

SCORES = [
'[BLA]',
'[POS]',
'[NEG]',
'[UNC]'
]


class generation_train(Dataset):
    def __init__(self, transform, image_root, ann_root, tokenizer, max_words=100, dataset='mimic_cxr', args=None):

        self.annotation = json.load(open(os.path.join(ann_root), 'r'))
        self.ann = self.annotation['train']
        self.transform = transform
        self.image_root = os.path.join(image_root, 'files')
        self.tokenizer = tokenizer
        self.max_words = max_words      
        self.dataset = dataset
        self.args = args
        self.retrieval_data_dir = getattr(args, 'retrieval_data_dir', 'data/mimic_cxr')
        self.clinical_features_dir = getattr(args, 'clinical_features_dir', None) or os.path.join(
            self.retrieval_data_dir, 'clinical_features'
        )
        with open(os.path.join(self.retrieval_data_dir, 'medclip_text_features.json'), 'r') as f:
            clip_features = [torch.tensor(json.loads(i.strip())) for i in f]
            # self.clip_features = np.array(json.load(f)) clip_features
        self.clip_features = torch.stack(clip_features,dim=0)

        with open(os.path.join(image_root, 'labels_indices_train.json'), 'r') as f:
            indices = [torch.tensor(json.loads(i.strip())) for i in f]
        self.indices = torch.stack(indices,dim=0)

        with open(os.path.join(self.retrieval_data_dir, 'hash_distance.json'), 'r') as f:
            self.hash_dist = [json.loads(line) for line in f]
        
        clinical_features_path = os.path.join(
            self.clinical_features_dir, 'train_clinical_features.npy'
        )
        if os.path.exists(clinical_features_path):
            self.clinical_features = np.load(clinical_features_path, allow_pickle=True).item()
            print(f"Loaded clinical features from {clinical_features_path}")
        else:
            print(f"Warning: Clinical features not found at {clinical_features_path}")
            self.clinical_features = {}

        
    def __len__(self):
        return len(self.ann)
    
    def __getitem__(self, index):    
        
        ann = self.ann[index]
        
        image_path = ann['image_path']
        image = Image.open(os.path.join(self.image_root, image_path[0])).convert('RGB')
        image = self.transform(image)
        
        cls_labels = ann['labels']
        prompt = [SCORES[l] for l in cls_labels]
        prompt = ' '.join(prompt)+' '
        caption = prompt + my_pre_caption(ann['report'], self.max_words)
        cls_labels = torch.from_numpy(np.array(cls_labels)).long()
        clip_indices = self.indices[index]
        clip_memory = self.clip_features[clip_indices]

        global_txt_path = self.ann[self.hash_dist[index][0]]['image_path'][0].replace('.jpg', '.npy')
        global_txt = np.load(os.path.join(self.retrieval_data_dir, 'medclip_txt_embeddings', global_txt_path))
        global_txt = torch.from_numpy(global_txt).to(dtype=torch.float32)

        # Load clinical features if available
        image_id = ann['id']
        if image_id in self.clinical_features:
            clinical_feature = torch.from_numpy(self.clinical_features[image_id]).float()
        else:
            # Return zero vector if clinical feature not available
            clinical_feature = torch.zeros(768, dtype=torch.float32)


        return image, caption, cls_labels, clip_memory, global_txt, clinical_feature
    
class generation_eval(Dataset):
    def __init__(self, transform, image_root, ann_root, tokenizer, max_words=100, split='val', dataset='mimic_cxr', args=None):
        self.annotation = json.load(open(os.path.join(ann_root), 'r'))
        if dataset == 'mimic_cxr':
            self.ann = self.annotation[split]
        else: # IU
            self.ann = self.annotation
        self.transform = transform
        self.max_words = max_words
        self.image_root = os.path.join(image_root, 'files') if dataset == 'mimic_cxr' else image_root
        self.tokenizer = tokenizer
        self.dataset = dataset
        self.args = args
        self.retrieval_data_dir = getattr(args, 'retrieval_data_dir', 'data/mimic_cxr')
        self.clinical_features_dir = getattr(args, 'clinical_features_dir', None) or os.path.join(
            self.retrieval_data_dir, 'clinical_features'
        )
        with open(os.path.join(self.retrieval_data_dir, 'medclip_text_features.json'), 'r') as f:
            clip_features = [torch.tensor(json.loads(i.strip())) for i in f]
            # self.clip_features = np.array(json.load(f)) clip_features
        self.clip_features = torch.stack(clip_features,dim=0)

        with open(os.path.join(image_root, f'labels_indices_{split}.json'), 'r') as f:
            indices = [torch.tensor(json.loads(i.strip())) for i in f]
        self.indices = torch.stack(indices,dim=0)

        clinical_features_path = os.path.join(
            self.clinical_features_dir, f'{split}_clinical_features.npy'
        )
        if os.path.exists(clinical_features_path):
            self.clinical_features = np.load(clinical_features_path, allow_pickle=True).item()
            print(f"Loaded clinical features from {clinical_features_path}")
        else:
            print(f"Warning: Clinical features not found at {clinical_features_path}")
            self.clinical_features = {}
        
    def __len__(self):
        return len(self.ann)
    
    def __getitem__(self, index):    
        
        ann = self.ann[index]
        image_path = ann['image_path']
        image = Image.open(os.path.join(self.image_root, image_path[0])).convert('RGB')
        image = self.transform(image)

        caption = my_pre_caption(ann['report'], self.max_words)
        cls_labels = ann['labels']
        cls_labels = torch.from_numpy(np.array(cls_labels))
        clip_indices = self.indices[index]
        clip_memory = self.clip_features[clip_indices]

        # Load clinical features if available
        image_id = ann['id']
        if image_id in self.clinical_features:
            clinical_feature = torch.from_numpy(self.clinical_features[image_id]).float()
        else:
            # Return zero vector if clinical feature not available
            clinical_feature = torch.zeros(768, dtype=torch.float32)

        return image, caption, cls_labels, clip_memory, clinical_feature
