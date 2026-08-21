import logging
import os
from abc import abstractmethod
import numpy as np
import time
import pandas as pd

import cv2
import torch

from .metrics_clinical import CheXbertMetrics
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
class BaseTester(object):
    def __init__(self, model, criterion_cls, metric_ftns, args, device):
        self.args = args
        self.model = model
        self.device = device

        self.chexbert_metrics = CheXbertMetrics('./checkpoints/stanford/chexbert/chexbert.pth', args.batch_size, device)

        logging.basicConfig(format='%(asctime)s - %(levelname)s - %(name)s -   %(message)s',
                            datefmt='%m/%d/%Y %H:%M:%S', level=logging.INFO)
        self.logger = logging.getLogger(__name__)


        self.criterion_cls = criterion_cls
        self.metric_ftns = metric_ftns

        self.epochs = self.args.epochs
        self.save_dir = self.args.save_dir

    @abstractmethod
    def test(self):
        raise NotImplementedError

    @abstractmethod
    def plot(self):
        raise NotImplementedError

class Tester(BaseTester):
    def __init__(self, model, criterion_cls, metric_ftns, args, device, test_dataloader):
        super(Tester, self).__init__(model, criterion_cls, metric_ftns, args, device)
        self.test_dataloader = test_dataloader

    def test_blip(self):
        self.logger.info('Start to evaluate in the test set.')
        log = dict()
        self.model.eval()
        with torch.no_grad():
            test_gts, test_res = [], []
            for batch_idx, (images, captions, cls_labels, clip_memory, clinical_feature) in enumerate(self.test_dataloader):
                images = images.to(self.device)
                clip_memory = clip_memory.to(self.device)
                clinical_feature = clinical_feature.to(self.device)
                ground_truths = captions
                reports, _, _ = self.model.generate(images, clip_memory, clinical_feature, sample=False, num_beams=self.args.beam_size, max_length=self.args.gen_max_len, min_length=self.args.gen_min_len)

                test_res.extend(reports)
                test_gts.extend(ground_truths)
                if batch_idx % 10 == 0:
                    print('{}/{}'.format(batch_idx, len(self.test_dataloader)))
            
            if getattr(self.args, 'save_reports', False):
                self.logger.info('Saving generated reports to CSV...')
                os.makedirs(self.save_dir, exist_ok=True)
                pred_csv_path = os.path.join(self.save_dir, 'predicted_reports.csv')
                pd.DataFrame({
                    'sample_index': range(len(test_res)),
                    'report': test_res,
                }).to_csv(pred_csv_path, index=False, encoding='utf-8')
                self.logger.info(f'Predicted reports saved to: {pred_csv_path}')

                if getattr(self.args, 'save_ground_truth_reports', False):
                    gt_csv_path = os.path.join(self.save_dir, 'ground_truth_reports.csv')
                    pd.DataFrame({
                        'sample_index': range(len(test_gts)),
                        'report': test_gts,
                    }).to_csv(gt_csv_path, index=False, encoding='utf-8')
                    self.logger.warning(
                        f'Ground-truth reports saved to: {gt_csv_path}. '
                        'Treat this file as sensitive clinical data.'
                    )

            test_met = self.metric_ftns({i: [gt] for i, gt in enumerate(test_gts)},
                                        {i: [re] for i, re in enumerate(test_res)})
            test_ce = self.chexbert_metrics.compute(
                test_gts, test_res, aggregation=self.args.ce_aggregation
            )

            log.update(**{'test_' + k: v for k, v in test_met.items()})
            log.update(**{'test_' + k: v for k, v in test_ce.items()})
        return log
