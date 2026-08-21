# CSMH-RRG

Reference implementation for the manuscript *Can Clinical Guidance and
Hyperbolic Geometry Reduce Long-Tailed Bias in Radiology Report Generation?*

## Reproducibility status

`configs/primary_mimic_cxr_full.json` and the MIMIC-CXR shell scripts record
the configuration used for the primary results in the manuscript: the
RADAR-filtered split of 162,955/1,286/2,461 samples, the Full CSMH-RRG model,
disease-wise macro CheXbert evaluation, and the validation BLEU-4 selection
rule. The configuration also records the selected checkpoint's SHA-256 hash,
state-dict dimensions and scalar values, and the full-precision primary test
metrics reported in the manuscript.

The protocol-aligned PromptMRG/REVTAF comparison is a separate retraining on a
different split with example-based CheXbert aggregation. Do not use the primary
scripts or its output to reproduce those underlined table entries, and do not
rank results across the two protocols.

The MIMIC-CXR annotations, retrieval features, clinical-context features,
checkpoints, and generated reports are excluded from version control under the
applicable data-use agreement. Each primary run writes its parsed arguments to
`run_config.json` next to the checkpoint. An authorized user must supply the
same base annotation, RADAR annotation, retrieval assets, and Full-model
checkpoint; the checkpoint hash in the configuration then verifies the
checkpoint identity.


## Requirements

- Python 3.10.18
- PyTorch 2.9.0 with a CUDA build compatible with the local system
- Dependencies listed in `requirements.txt`

The reported experiments used Ubuntu 24.04 and an NVIDIA GeForce RTX 4090 D
GPU. CUDA and driver versions were not fixed by the manuscript and must be
recorded for a new reproduction run.

Create an environment and install the dependencies:

```bash
git clone https://github.com/tinkerbellqwq/CSMH-RRG.git
cd CSMH-RRG

conda create -n CSMH-RRG python=3.10
conda activate CSMH-RRG
pip install -r requirements.txt
```

## Data Preparation

### MIMIC-CXR

Download MIMIC-CXR-JPG from
[PhysioNet](https://physionet.org/content/mimic-cxr-jpg/2.0.0/). The primary
protocol requires **two** non-redistributed annotation files:

- A base annotation with `train`, `val`, and `test` lists, whose order matches
  `labels_indices_{split}.json` and `hash_distance.json`. Each sample must
  include the fields below.
- `radar_annotation.json`, with `train`, `val`, and `test` dictionaries keyed
  by sample `id` and a nonempty `findings` field for retained samples. The
  loader filters the base lists in their original order and replaces only the
  report-generation target with this RADAR Findings text. This preserves the
  alignment of samples, retrieval indices, and retrieval neighbors.

The RADAR-filtered primary partition contains 162,955 training, 1,286
validation, and 2,461 test samples. A base-annotation sample must include:

- `id`
- `study_id`
- `image_path`
- `report`
- `labels`

The RADAR annotation format is produced by
[`data_preparation/annotation_libra2radar.py`](https://github.com/wjhou/Radar/tree/main/data_preparation)
in [RADAR](https://github.com/wjhou/Radar), which converts the LIBRA
train/valid/eval Findings files into `train`/`val`/`test` dictionaries. The
upstream revision used for these release instructions is pinned in
`configs/primary_mimic_cxr_full.json`.

The retrieval branch also requires the following precomputed files:

- `medclip_text_features.json`
- `labels_indices_train.json`
- `labels_indices_val.json`
- `labels_indices_test.json`
- `hash_distance.json`
- `medclip_txt_embeddings/`
- `base_probs.json`

These are the subset of retrieval assets used by this implementation from the
[REVTAF-RRG](https://github.com/banbooliang/REVTAF-RRG) preparation pipeline.
That release documents them as features extracted with pretrained MedKLIP; its
exact upstream revision is pinned in `configs/primary_mimic_cxr_full.json`.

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

Align the four manuscript fields (Indication, History, Comparison, and
Technique) with the base annotation; the primary loader subsequently selects
the RADAR-filtered subset by id:

```bash
python preprocess/extract_clinical_context.py \
  --clinical_context_path data/mimic_cxr/clinical_context.json \
  --annotation_path "$MIMIC_CXR_BASE_ANNOTATION_PATH" \
  --output_path data/mimic_cxr/clinical_context_texts.json
```

Encode the aligned text with
[BiomedVLP-CXR-BERT-specialized](https://huggingface.co/microsoft/BiomedVLP-CXR-BERT-specialized).
Place the model at `BiomedVLP-CXR-BERT-specialized/`, then run from the
repository root:

```bash
python preprocess/encode_clinical_features.py \
  --clinical_texts_path data/mimic_cxr/clinical_context_texts.json \
  --output_dir data/mimic_cxr/clinical_features \
  --model_path BiomedVLP-CXR-BERT-specialized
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
│   │   ├── <base_mimic_annotation>.json
│   │   ├── radar_annotation.json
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
│       └── <iu_annotation>.json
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

The scripts use `data/mimic_cxr` by default. Set the data directory, the base
annotation, and the RADAR annotation before training:

```bash
export MIMIC_CXR_DIR=/path/to/mimic_cxr
export MIMIC_CXR_BASE_ANNOTATION_PATH=/path/to/base_mimic_annotation.json
export RADAR_ANNOTATION_PATH=/path/to/radar_annotation.json
bash train_mimic_cxr.sh
```

Checkpoints and training outputs are written to the directory specified by
`--save_dir` in `train_mimic_cxr.sh`.

## Evaluation

Evaluate the Full CSMH-RRG checkpoint on the primary MIMIC-CXR protocol:

```bash
export MIMIC_CXR_DIR=/path/to/mimic_cxr
export MIMIC_CXR_BASE_ANNOTATION_PATH=/path/to/base_mimic_annotation.json
export RADAR_ANNOTATION_PATH=/path/to/radar_annotation.json
export CHECKPOINT_PATH=/path/to/primary_mimic_cxr_full/model_best.pth
bash test_mimic_cxr.sh
```

Evaluate on IU X-Ray:

```bash
export IU_XRAY_DIR=/path/to/iu_xray
export MIMIC_CXR_DIR=/path/to/mimic_cxr
export IU_XRAY_ANNOTATION_PATH=/path/to/iu_annotation.json
export CHECKPOINT_PATH=/path/to/primary_mimic_cxr_full/model_best.pth
bash test_iu_xray.sh
```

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
