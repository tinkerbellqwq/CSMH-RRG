import json
import torch
import numpy as np
from tqdm import tqdm
import os
from transformers import AutoTokenizer, AutoModel

class MedKLIPEncoder:
    def __init__(self, model_path='../BiomedVLP-CXR-BERT-specialized', device='cuda'):
        """
        Initialize the MedKLIP encoder
        """
        self.device = device
        print(f'Loading model from {model_path}...')
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(model_path, trust_remote_code=True).to(device)
        self.model.eval()
        print(f'Model loaded successfully on {device}')
        
    @torch.no_grad()
    def encode_text(self, texts, batch_size=32):
        """
        Batch encoding of text Args:
        Args:
            texts: List[str], List of texts
            batch_size: int, Batch size
        Returns:
            features: np.ndarray, shape [N, hidden_dim]
        """
        all_features = []
        
        for i in tqdm(range(0, len(texts), batch_size), desc='Encoding'):
            batch_texts = texts[i:i+batch_size]
            
            # Tokenize
            inputs = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors='pt'
            ).to(self.device)
            
            # Encode
            outputs = self.model(**inputs)
            
            features = outputs.last_hidden_state[:, 0, :]  # [batch, hidden_dim]
            
            all_features.append(features.cpu().numpy())
        
        return np.concatenate(all_features, axis=0)

def main():
    clinical_texts_path = '../data/mimic_cxr/clinical_context_texts.json'
    
    if not os.path.exists(clinical_texts_path):
        print(f'Error: {clinical_texts_path} not found!')
        print('Please run extract_clinical_context.py first.')
        return
    
    with open(clinical_texts_path, 'r') as f:
        clinical_texts = json.load(f)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Using device: {device}')
    encoder = MedKLIPEncoder(device=device)
    

    for split in ['train', 'val', 'test']:
        print(f'\n{"="*50}')
        print(f'Processing {split} split...')
        print(f'{"="*50}')
        
        image_ids = list(clinical_texts[split].keys())
        texts = [clinical_texts[split][img_id] for img_id in image_ids]
        
        empty_count = sum(1 for t in texts if not t)
        print(f'Total samples: {len(texts)}')
        print(f'Empty clinical context: {empty_count}')
        print(f'Non-empty clinical context: {len(texts) - empty_count}')
        
        texts = [t if t else '[NO CLINICAL CONTEXT]' for t in texts]
        
        print(f'\nEncoding {len(texts)} texts...')
        features = encoder.encode_text(texts, batch_size=32)
        
        print(f'Encoded features shape: {features.shape}')
        print(f'Feature stats: mean={features.mean():.4f}, std={features.std():.4f}')
        
        features_dict = {img_id: features[i] for i, img_id in enumerate(image_ids)}
        
        output_dir = '../data/mimic_cxr/clinical_features'
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, f'{split}_clinical_features.npy')
        
        np.save(output_path, features_dict)
        print(f'Saved to {output_path}')
        
        loaded = np.load(output_path, allow_pickle=True).item()
        print(f'Verification: loaded {len(loaded)} features')
        if image_ids:
            print(f'Feature shape: {loaded[image_ids[0]].shape}')
    
    print(f'\n{"="*50}')
    print('All splits processed successfully!')
    
    # Save feature-dimension metadata.
    feature_dim = features.shape[1]
    config = {
        'clinical_feature_dim': int(feature_dim),
        'model_name': 'microsoft/BiomedVLP-CXR-BERT-specialized',
        'encoding_method': 'cls_token'
    }
    
    config_path = '../data/mimic_cxr/clinical_features/config.json'
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    print(f'\nSaved config to {config_path}')
    print(f'Clinical feature dimension: {feature_dim}')

if __name__ == '__main__':
    main()
