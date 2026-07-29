"""
Extract clinical context from MIMIC-CXR
Refer to the implementation of Radar
"""
import json
import os
import argparse
from tqdm import tqdm

def construct_clinical_context(indications):
    context = []
    for key in ['Indication', 'History', 'Comparison', 'Technique', 'Prior Findings']:
        if key in indications and indications[key]:
            context.append(f"{key}: {indications[key]}")
    
    return '\n'.join(context) if context else ''

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--clinical_context_path',
        default='data/mimic_cxr/clinical_context.json',
        help='source clinical context JSON',
    )
    parser.add_argument(
        '--annotation_path',
        default='data/mimic_cxr/mimic_annotation_promptmrg.json',
        help='PromptMRG annotation JSON',
    )
    parser.add_argument(
        '--output_path',
        default='data/mimic_cxr/clinical_context_texts.json',
        help='output JSON containing sensitive clinical text',
    )
    args = parser.parse_args()

    with open(args.clinical_context_path, 'r') as f:
        clinical_data = json.load(f)
    
    with open(args.annotation_path, 'r') as f:
        annotation = json.load(f)
    
    clinical_texts = {
        'train': {},
        'val': {},
        'test': {}
    }
    
    for split in ['train', 'val', 'test']:
        split_data = annotation[split]
        print(f'Found {len(split_data)} samples in {split}')
        
        for item in tqdm(split_data, desc=f'Processing {split}'):
            image_id = item['id']
            study_id = f"s{item['study_id']}"
            
            indications = clinical_data.get(study_id, {})
            
            clinical_text = construct_clinical_context(indications)
            clinical_texts[split][image_id] = clinical_text
    
    output_dir = os.path.dirname(args.output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(args.output_path, 'w') as f:
        json.dump(clinical_texts, f, indent=2)
    
    print(f'Saved clinical context texts to {args.output_path}')
    
    print('\n=== Statistics ===')
    for split in ['train', 'val', 'test']:
        total = len(clinical_texts[split])
        non_empty = sum(1 for v in clinical_texts[split].values() if v)
        empty = total - non_empty
        print(f'{split}: {non_empty}/{total} samples have clinical context ({empty} empty)')
        
if __name__ == '__main__':
    main()
