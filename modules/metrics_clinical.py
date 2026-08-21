import os
from .chexbert import CheXbert
import numpy as np

"""
0 = blank/not mentioned
1 = positive
2 = negative
3 = uncertain
"""

CONDITIONS = [
    'enlarged_cardiomediastinum',
    'cardiomegaly',
    'lung_opacity',
    'lung_lesion',
    'edema',
    'consolidation',
    'pneumonia',
    'atelectasis',
    'pneumothorax',
    'pleural_effusion',
    'pleural_other',
    'fracture',
    'support_devices',
    'no_finding',
]

class CheXbertMetrics():
    def __init__(self, checkpoint_path, mbatch_size, device):
        self.checkpoint_path = checkpoint_path
        self.mbatch_size = mbatch_size
        self.device = device
        self.chexbert = CheXbert(self.checkpoint_path, self.device,).to(self.device)

    def mini_batch(self, gts, res, mbatch_size=16):
        length = len(gts)
        assert length == len(res)
        for i in range(0, length, mbatch_size):
            yield gts[i:min(i + mbatch_size, length)], res[i:min(i + mbatch_size, length)]

    def compute(self, gts, res, aggregation='disease_macro'):
        if aggregation not in {'disease_macro', 'example'}:
            raise ValueError(f'Unsupported CheXbert aggregation: {aggregation}')

        gts_chexbert = []
        res_chexbert = []
        for gt, re in self.mini_batch(gts, res, self.mbatch_size):
            gt_chexbert = self.chexbert(list(gt)).tolist()
            re_chexbert = self.chexbert(list(re)).tolist()
            gts_chexbert += gt_chexbert
            res_chexbert += re_chexbert
        gts_chexbert = np.array(gts_chexbert)
        res_chexbert = np.array(res_chexbert)

        res_chexbert = (res_chexbert == 1)
        gts_chexbert = (gts_chexbert == 1)

        tp = (res_chexbert * gts_chexbert).astype(float)

        fp = (res_chexbert * ~gts_chexbert).astype(float)
        fn = (~res_chexbert * gts_chexbert).astype(float)

        tp_cls = tp.sum(0)
        fp_cls = fp.sum(0)
        fn_cls = fn.sum(0)

        tp_eg = tp.sum(1)
        fp_eg = fp.sum(1)
        fn_eg = fn.sum(1)

        precision_class = np.nan_to_num(tp_cls / (tp_cls + fp_cls))
        recall_class = np.nan_to_num(tp_cls / (tp_cls + fn_cls))
        f1_class = np.nan_to_num(tp_cls / (tp_cls + 0.5 * (fp_cls + fn_cls)))

        example_precision = np.nan_to_num(tp_eg / (tp_eg + fp_eg)).mean()
        example_recall = np.nan_to_num(tp_eg / (tp_eg + fn_eg)).mean()
        example_f1 = np.nan_to_num(tp_eg / (tp_eg + 0.5 * (fp_eg + fn_eg))).mean()
        macro_precision = precision_class.mean()
        macro_recall = recall_class.mean()
        macro_f1 = f1_class.mean()

        if aggregation == 'disease_macro':
            precision, recall, f1 = macro_precision, macro_recall, macro_f1
        else:
            precision, recall, f1 = example_precision, example_recall, example_f1

        scores = {
            # The unqualified CE values follow the selected protocol.
            'ce_precision': float(precision),
            'ce_recall': float(recall),
            'ce_f1': float(f1),
            # Record both protocols to make non-comparable results explicit.
            'ce_precision_disease_macro': float(macro_precision),
            'ce_recall_disease_macro': float(macro_recall),
            'ce_f1_disease_macro': float(macro_f1),
            'ce_precision_example': float(example_precision),
            'ce_recall_example': float(example_recall),
            'ce_f1_example': float(example_f1),
            'ce_num_examples': float(len(res_chexbert)),
        }
        return scores
    def _get_multistate_labels(self, gts, res):
        gts_chexbert = []
        res_chexbert = []
        for gt, re in self.mini_batch(gts, res, self.mbatch_size):
            gt_chexbert_batch = self.chexbert(list(gt)).tolist()  # [B, 14]
            re_chexbert_batch = self.chexbert(list(re)).tolist()  # [B, 14]
            gts_chexbert += gt_chexbert_batch
            res_chexbert += re_chexbert_batch
        gts_chexbert = np.array(gts_chexbert)  # [N, 14]
        res_chexbert = np.array(res_chexbert)  # [N, 14]
        return gts_chexbert, res_chexbert
    def compute_posneg_per_class(self, gts, res):
            """
            For each disease j, retain only samples whose ground-truth label is
            either 1 (positive) or 2 (negative), then compute the binary macro F1
            and sign accuracy for labels 1 and 2.
            """
            from sklearn.metrics import precision_recall_fscore_support
            gts_chexbert, res_chexbert = self._get_multistate_labels(gts, res)  # [N, 14]
            N, C = gts_chexbert.shape

            results = []

            for j, cond in enumerate(CONDITIONS):
                y_true = gts_chexbert[:, j]  # [N]
                y_pred = res_chexbert[:, j]  # [N]

                # Retain only samples with positive or negative ground-truth labels.
                mask = np.isin(y_true, [1, 2])
                y_true = y_true[mask]
                y_pred = y_pred[mask]

                if y_true.size == 0:
                    prec = rec = f1 = acc = 0.0
                else:
                    # Binary macro F1 for labels 1 and 2 with equal class weights.
                    prec, rec, f1, _ = precision_recall_fscore_support(
                        y_true, y_pred,
                        labels=[1, 2],      # Evaluate only labels 1 and 2.
                        average='macro',
                        zero_division=0,
                    )
                    # Sign accuracy: positive remains positive and negative remains negative.
                    acc = (y_true == y_pred).mean()

                results.append({
                    'condition': cond,
                    'precision_macro_posneg': float(prec),
                    'recall_macro_posneg': float(rec),
                    'f1_macro_posneg': float(f1),
                    'sign_accuracy': float(acc),
                    'num_posneg_samples': int(y_true.shape[0]),
                })

            return results

