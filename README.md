# Med-PromptMRG


## Requirements

- Python 3.10
- PyTorch with a CUDA version compatible with the local system
- Dependencies listed in `requirements.txt`

Create an environment and install the dependencies:

```bash
git clone git@gitee.com:tinkerbellqwq/CSMH-RRG.git
cd CSMH-RRG

conda create -n CSMH-RRG python=3.10
conda activate CSMH-RRG
pip install -r requirements.txt
```

## Data Preparation

### MIMIC-CXR

Download MIMIC-CXR-JPG from
[PhysioNet](https://physionet.org/content/mimic-cxr-jpg/2.0.0/) and prepare the
PromptMRG-style split annotation. The annotation must contain `train`, `val`,
and `test` splits with at least the following fields for each sample:

- `id`
- `study_id`
- `image_path`
- `report`
- `labels`

The retrieval branch also requires the following precomputed files:

- `medclip_text_features.json`
- `labels_indices_train.json`
- `labels_indices_val.json`
- `labels_indices_test.json`
- `hash_distance.json`
- `medclip_txt_embeddings/`
- `base_probs.json`

These assets follow the retrieval-data preparation used by
[REVTAF-RRG](https://github.com/banbooliang/REVTAF-RRG). Refer to that
repository for the corresponding feature extraction and download instructions.

### IU X-Ray

Download the IU X-Ray images and annotation following
[R2Gen](https://github.com/cuhksz-nlp/R2Gen). The provided test script expects
the dataset under `data/iu_xray/` by default. Place
`labels_indices_test.json` in the configured IU X-Ray image directory, as
required by the current data loader.

### Clinical Context

Following [RADAR](https://github.com/wjhou/Radar), first extract clinical
context from MIMIC-CXR using
[MIMIC-Code](https://github.com/MIT-LCP/mimic-code). Save the resulting mapping
as:

```text
data/mimic_cxr/clinical_context.json
```

The expected format is:

```json
{
  "s50414267": {
    "Indication": "...",
    "History": "...",
    "Comparison": "...",
    "Technique": "..."
  }
}
```

Align the clinical context with the report annotation:

```bash
python preprocess/extract_clinical_context.py \
  --clinical_context_path data/mimic_cxr/clinical_context.json \
  --annotation_path data/mimic_cxr/mimic_annotation_promptmrg.json \
  --output_path data/mimic_cxr/clinical_context_texts.json
```

Encode the aligned text with
[BiomedVLP-CXR-BERT-specialized](https://huggingface.co/microsoft/BiomedVLP-CXR-BERT-specialized).
Place the model at `BiomedVLP-CXR-BERT-specialized/`, then run:

```bash
cd preprocess
python encode_clinical_features.py
cd ..
```

This produces:

```text
data/mimic_cxr/clinical_features/
├── train_clinical_features.npy
├── val_clinical_features.npy
├── test_clinical_features.npy
└── config.json
```

If a clinical feature is unavailable for a sample, the data loader uses a
zero-vector fallback.

### CheXbert

Download `chexbert.pth` for clinical-efficacy evaluation and place it at:

```text
checkpoints/stanford/chexbert/chexbert.pth
```

The checkpoint used by PromptMRG is available from
[Google Drive](https://drive.google.com/file/d/1Qj5yM62FlASGRnW1hH0DDtCENuqGtt7L/view).

## Expected Directory Structure

```text
CSMH-RRG/
├── checkpoints/
│   └── stanford/chexbert/chexbert.pth
├── data/
│   ├── mimic_cxr/
│   │   ├── files/
│   │   ├── mimic_annotation_promptmrg.json
│   │   ├── base_probs.json
│   │   ├── medclip_text_features.json
│   │   ├── hash_distance.json
│   │   ├── labels_indices_train.json
│   │   ├── labels_indices_val.json
│   │   ├── labels_indices_test.json
│   │   ├── medclip_txt_embeddings/
│   │   ├── clinical_context.json
│   │   ├── clinical_context_texts.json
│   │   └── clinical_features/
│   └── iu_xray/
│       ├── images/
│       │   └── labels_indices_test.json
│       └── iu_annotation_promptmrg.json
├── models/
│   ├── blip.py
│   ├── csm.py
│   └── hpc.py
├── main_train.py
├── main_test.py
├── train_mimic_cxr.sh
├── test_mimic_cxr.sh
└── test_iu_xray.sh
```

## Training

The scripts use `data/mimic_cxr` by default. To use another location, set
`MIMIC_CXR_DIR`:

```bash
export MIMIC_CXR_DIR=/path/to/mimic_cxr
bash train_mimic_cxr.sh
```

Checkpoints and training outputs are written to the directory specified by
`--save_dir` in `train_mimic_cxr.sh`.

## Evaluation

Evaluate on MIMIC-CXR:

```bash
export MIMIC_CXR_DIR=/path/to/mimic_cxr
bash test_mimic_cxr.sh
```

Evaluate on IU X-Ray:

```bash
export IU_XRAY_DIR=/path/to/iu_xray
export MIMIC_CXR_DIR=/path/to/mimic_cxr
bash test_iu_xray.sh
```

Update `--load_pretrained` in the corresponding script to point to the desired
checkpoint.

Generated reports are not saved by default. Pass `--save_reports` to export
predictions. Ground-truth reports are exported only when both `--save_reports`
and `--save_ground_truth_reports` are specified.

## Privacy

MIMIC-CXR annotations, clinical context, encoded clinical features, generated
reports, checkpoints, and local environment files may contain sensitive or
site-specific information. They are excluded from version control and should be
stored and shared according to the applicable data-use agreement.

## Acknowledgments

This implementation is developed primarily with reference to:

- [REVTAF-RRG](https://github.com/banbooliang/REVTAF-RRG): retrieval-enhanced
  visual-text representation and hyperbolic modeling.
- [RADAR](https://github.com/wjhou/Radar): clinical-context extraction and
  supplementary knowledge injection.

It also builds on or uses components from:

- [PromptMRG](https://github.com/jhb86253817/PromptMRG)
- [R2Gen](https://github.com/cuhksz-nlp/R2Gen)
- [BLIP](https://github.com/salesforce/BLIP)
- [MedKLIP](https://github.com/MediaBrain-SJTU/MedKLIP)
- [CheXbert](https://github.com/stanfordmlgroup/CheXbert)

Please cite the corresponding upstream papers and repositories when using their
code, pretrained features, or data-processing pipelines.

## License

This repository is released under the [MIT License](LICENSE).
