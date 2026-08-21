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


def _load_radar_annotation(path):
    """Load the RADAR annotation used to define the primary MIMIC-CXR subset."""
    with open(path, 'r', encoding='utf-8') as f:
        annotation = json.load(f)
    if not isinstance(annotation, dict):
        raise ValueError('RADAR annotation must be a JSON object with train, val, and test splits.')
    return annotation


def _filter_primary_split(original_ann, split, radar_annotation_path):
    """Filter a base MIMIC-CXR split in base order using RADAR Findings text.

    Retrieval indices are produced in the base-annotation order.  Returning
    the retained base indices keeps those inputs aligned after filtering.
    """
    if radar_annotation_path is None:
        return original_ann, list(range(len(original_ann)))

    radar_annotation = _load_radar_annotation(radar_annotation_path)
    if split not in radar_annotation or not isinstance(radar_annotation[split], dict):
        raise ValueError(
            f'RADAR annotation {radar_annotation_path!r} does not contain a dictionary split {split!r}.'
        )

    filtered_ann = []
    retained_indices = []
    for original_index, sample in enumerate(original_ann):
        radar_sample = radar_annotation[split].get(str(sample['id']))
        if radar_sample is None:
            continue
        findings = radar_sample.get('findings')
        if not isinstance(findings, str) or not findings.strip():
            continue

        # Preserve the base annotation and use RADAR Findings only as the
        # generation target for the primary protocol.
        filtered_sample = dict(sample)
        filtered_sample['report'] = findings
        filtered_ann.append(filtered_sample)
        retained_indices.append(original_index)

    if not filtered_ann:
        raise ValueError(
            f'No {split!r} samples from the base annotation matched the supplied RADAR annotation.'
        )

    print(
        f'Filtered {split} samples with RADAR annotation: '
        f'{len(original_ann)} -> {len(filtered_ann)}'
    )
    return filtered_ann, retained_indices


class generation_train(Dataset):
    def __init__(self, transform, image_root, ann_root, tokenizer, max_words=100, dataset='mimic_cxr', args=None):

        self.annotation = json.load(open(os.path.join(ann_root), 'r'))
        self.original_ann = self.annotation['train']
        self.ann, retained_indices = _filter_primary_split(
            self.original_ann,
            'train',
            getattr(args, 'radar_annotation_path', None) if dataset == 'mimic_cxr' else None,
        )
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
        original_indices = torch.stack(indices,dim=0)
        if len(original_indices) != len(self.original_ann):
            raise ValueError(
                'labels_indices_train.json must have one entry per base training annotation before RADAR filtering.'
            )
        self.indices = original_indices[retained_indices]

        with open(os.path.join(self.retrieval_data_dir, 'hash_distance.json'), 'r') as f:
            original_hash_dist = [json.loads(line) for line in f]
        if len(original_hash_dist) != len(self.original_ann):
            raise ValueError(
                'hash_distance.json must have one line per base training annotation before RADAR filtering.'
            )
        self.hash_dist = [original_hash_dist[index] for index in retained_indices]
        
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

        retrieved_index = self.hash_dist[index][0]
        global_txt_path = self.original_ann[retrieved_index]['image_path'][0].replace('.jpg', '.npy')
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
            original_ann = self.annotation[split]
            self.ann, retained_indices = _filter_primary_split(
                original_ann,
                split,
                getattr(args, 'radar_annotation_path', None),
            )
        else: # IU
            self.ann = self.annotation
            retained_indices = list(range(len(self.ann)))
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
        original_indices = torch.stack(indices,dim=0)
        expected_length = len(original_ann) if dataset == 'mimic_cxr' else len(self.ann)
        if len(original_indices) != expected_length:
            raise ValueError(
                f'labels_indices_{split}.json must have one entry per base annotation before RADAR filtering.'
            )
        self.indices = original_indices[retained_indices]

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
