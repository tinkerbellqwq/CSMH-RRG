import os
import json
import setproctitle
import torch
from torch import nn
import argparse
import numpy as np
from modules.metrics import compute_scores
from modules.trainer import Trainer
from models.blip import blip_decoder
import torch.distributed as dist
from dataset import create_dataset 
from dataset import create_sampler 
from dataset import create_loader 
from modules import utils
from transformers import BertTokenizer 

os.environ['TOKENIZERS_PARALLELISM'] = 'True'

import torch.nn.functional as F


def parse_agrs():
    parser = argparse.ArgumentParser()

    # Data input settings
    parser.add_argument('--image_dir', type=str, default='data/mimic_cxr', help='the path to the directory containing the data.')
    parser.add_argument('--ann_path', type=str, required=True, help='path to the annotation JSON for the selected experimental protocol.')
    parser.add_argument(
        '--radar_annotation_path',
        type=str,
        default=None,
        help='optional RADAR annotation used to filter a base MIMIC-CXR annotation while preserving retrieval-index alignment.',
    )
    parser.add_argument('--retrieval_data_dir', type=str, default='data/mimic_cxr', help='directory containing retrieval features and indices')
    parser.add_argument('--clinical_features_dir', type=str, default=None, help='directory containing encoded clinical features')
    parser.add_argument('--image_size', type=int, default=224, help='input image size')

    # Data loader settings
    parser.add_argument('--dataset_name', type=str, default='mimic_cxr', choices=['iu_xray', 'mimic_cxr'], help='the dataset to be used.')
    parser.add_argument('--threshold', type=int, default=10, help='the cut off frequency for the words.')
    parser.add_argument('--num_workers', type=int, default=8, help='the number of workers for dataloader.')
    parser.add_argument('--batch_size', type=int, default=16, help='the number of samples for a batch')

    # Model settings 
    parser.add_argument('--load_pretrained', type=str, default=None, help='pretrained path if any')

    # Sample related
    parser.add_argument('--beam_size', type=int, default=3, help='the beam size when beam searching.')
    parser.add_argument('--gen_max_len', type=int, default=150, help='the maximum token length for text generation.')
    parser.add_argument('--gen_min_len', type=int, default=100, help='the minimum token length for text generation.')

    # Trainer settings
    parser.add_argument('--n_gpu', type=int, default=1, help='the number of gpus to be used.')
    parser.add_argument('--epochs', type=int, default=6, help='the number of training epochs.')
    parser.add_argument('--save_dir', type=str, default='results/primary_mimic_cxr_full', help='the path to save the models.')
    parser.add_argument('--monitor_metric', type=str, default='BLEU_4', help='validation metric used to select the checkpoint.')

    # Optimization
    parser.add_argument('--init_lr', type=float, default=5e-5, help='.')
    parser.add_argument('--min_lr', type=float, default=5e-6, help='.')
    parser.add_argument('--warmup_lr', type=float, default=5e-7, help='.')
    parser.add_argument('--weight_decay', type=float, default=0.05, help='the weight decay.')
    parser.add_argument('--warmup_steps', type=int, default=2000, help='.')

    # Others
    parser.add_argument('--seed', type=int, default=456789, help='random seed.')
    parser.add_argument('--distributed', default=True, type=bool)
    parser.add_argument('--dist_url', default='env://', help='url used to set up distributed     training')
    parser.add_argument('--device', default='cuda')

    # cls head
    parser.add_argument('--cls_weight', type=float, default=4, help='Loss weight of classification branch.')
    parser.add_argument('--clip_k', type=int, default=21, help='Number of retrieved reports from database.')
    parser.add_argument(
        '--ce_aggregation',
        choices=['disease_macro', 'example'],
        default='disease_macro',
        help='CheXbert aggregation used for the primary reported CE metrics.',
    )

    ## OT Attention
    parser.add_argument('--d_model', type=int, default=1024, help='d_model of OT attention.')
    parser.add_argument('--nhead', type=int, default=8, help='n_head of OT attention.')
    parser.add_argument('--two_stage_class_embed_share', default=False, help='num_layers of OT attention.')
    parser.add_argument('--align_weight', type=float, default=1, help='align_weight of global and local alignment.')


    parser.add_argument('--process_name', type=str, default='primary_mimic_cxr_full', help='process title.')

    # prototypes 
    parser.add_argument('--prototypes_dim', type=int, default=512, help='the dimension of the hyperbolic prototypes.')
    parser.add_argument(
        '--prototypes_train_c',
        action=argparse.BooleanOptionalAction,
        default=True,
        help='jointly optimize the Poincare-ball curvature parameter.',
    )

    args = parser.parse_args()
    return args


def main():
    # parse arguments
    args = parse_agrs()
    setproctitle.setproctitle(args.process_name)


    utils.init_distributed_mode(args) # from blip
    device = torch.device(args.device)

    if utils.is_main_process:
        os.makedirs(args.save_dir, exist_ok=True)
        with open(os.path.join(args.save_dir, 'run_config.json'), 'w', encoding='utf-8') as f:
            json.dump(vars(args), f, indent=2, sort_keys=True)

    # fix random seeds
    seed = args.seed + utils.get_rank() # from blip
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = True

    # create tokenizer
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    tokenizer.add_special_tokens({'bos_token': '[DEC]'})
    tokenizer.add_tokens(['[BLA]', '[POS]', '[NEG]', '[UNC]'])

    #### Dataset #### 
    print("Creating dataset...")
    train_dataset, val_dataset, test_dataset = create_dataset('generation_%s'%args.dataset_name, tokenizer, args)
    print('number of training samples: %d'%len(train_dataset))
    print('number of validation samples: %d'%len(val_dataset))
    print('number of testing samples: %d'%len(test_dataset))

    # distribution of diseases
    with open(os.path.join(args.retrieval_data_dir, 'base_probs.json'), 'r') as f:
        base_probs = json.load(f)
    # normalize
    base_probs = np.array(base_probs) / np.max(base_probs)
    # add extra probs for 4 auxiliry diseases
    base_probs = np.append(base_probs, [1,1,1,1])

    if args.distributed:
        num_tasks = utils.get_world_size()
        global_rank = utils.get_rank()            
        samplers = create_sampler([train_dataset,val_dataset,test_dataset], [True,False,False], num_tasks, global_rank)         
        samplers = [samplers[0], None, None]
    else:
        samplers = [None, None, None]

    train_dataloader, val_dataloader, test_dataloader = create_loader([train_dataset, val_dataset, test_dataset], samplers, batch_size=[args.batch_size]*3, num_workers=[args.num_workers, args.num_workers, args.num_workers], is_trains=[True, False, False], collate_fns=[None, None, None]) 

    # build model architecture
    labels_temp = ['[BLA]'] * 18 # for calculate length only
    prompt_temp = ' '.join(labels_temp)+' '
    model = blip_decoder(
        args,
        tokenizer,
        image_size=args.image_size,
        prompt=prompt_temp,
    )
    if args.load_pretrained:
        state_dict = torch.load(args.load_pretrained, map_location="cpu")
        msg = model.load_state_dict(state_dict, strict=False)
        print("load checkpoint from {}".format(args.load_pretrained))

    criterion_cls = nn.CrossEntropyLoss()
    metrics = compute_scores

    model = model.to(device)   
    model_without_ddp = model
    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu], find_unused_parameters=True)
        model_without_ddp = model.module    

    # build trainer and start to train
    trainer = Trainer(model, criterion_cls, base_probs, metrics, args, train_dataloader, val_dataloader, test_dataloader, device, utils.is_main_process)
    trainer.train()

if __name__ == '__main__':
    main()
