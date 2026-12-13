# Evaluation stage

This directory contains the FOV and WSI zero-shot evaluation tools used by LACONIC.

## Scope

FOV zero-shot evaluation covers 12 tasks: CRC-100K, CRC-MSI, RenalCell, Osteo, TCGA-UT, SICAP, BACH, SkinCancer, Databiox, PatchCamelyon, ColonPath, and BRACS.

WSI zero-shot evaluation covers COAD, RCC, BRCA, LUNG, and BRACS using the MI-Zero top-j protocol. `wsi_zeroshot.py` defaults to class-wise top-100 patch-logit pooling. Features are read from HDF5 in chunks, while matrix products and top-j selection run on CUDA.

WSI linear-probe code is not included. For supervised WSI experiments, both ABMIL and ACMIL use the implementations from the ACMIL repository.

## Install

```bash
python -m pip install -r requirements-evaluation.txt
python -m pip install -e . --no-deps
```

OpenSlide also requires its native shared library. Install the build matching the evaluation server before running WSI region extraction.

## Input format

Prompt JSON files use this structure:

```json
{
  "0": {
    "classnames": {"dataset_label": ["name", "synonym"]},
    "templates": ["an H&E image of CLASSNAME."]
  }
}
```

Set `LACONIC_PROMPT_ROOT` to the configured prompt directory. FOV prompt keys must exactly match the ImageFolder class directories. WSI `label_map` keys must exactly match both the metadata labels and prompt keys.

## FOV zero-shot

Arrange each task as an ImageFolder tree and set `LACONIC_FOV_ROOT` and `LACONIC_PROMPT_ROOT`, then run:

```bash
python -m evaluation.fov_zeroshot \
  --config evaluation/configs/fov_tasks.example.json \
  --model-name ViT-B-16 \
  --checkpoint "$PLACONIC_B_CHECKPOINT" \
  --precision bf16
```

The output contains balanced accuracy and weighted F1. `--tasks` may select a subset, but the config must still declare all 12 tasks.

## WSI feature extraction

The lookup CSV maps `slide_id` to `filepath`. Every task CSV contains a `slide_id` column. Region HDF5 files contain `actual_coords`, `virtual_coords`, `level`, and `patch_step` datasets.

```bash
python -m evaluation.wsi_encode \
  --config evaluation/configs/wsi_encode.example.json \
  --model-name ViT-B-16 \
  --checkpoint "$PLACONIC_B_CHECKPOINT" \
  --run-name placonic-b \
  --wsi-lookup-csv "$WSI_LOOKUP_CSV" \
  --region-root "$WSI_REGION_ROOT" \
  --output-root "$LACONIC_WSI_FEATURE_ROOT" \
  --precision bf16
```

Use `--shard-rank` and `--num-shards` to split slides across independent jobs. The default output storage is float32; float16 and packed bfloat16 HDF5 storage are also supported.

## WSI zero-shot

After setting the configured metadata, feature, and prompt roots:

```bash
python -m evaluation.wsi_zeroshot \
  --config evaluation/configs/wsi_tasks.example.json \
  --model-name ViT-B-16 \
  --checkpoint "$PLACONIC_B_CHECKPOINT" \
  --top-j 100 \
  --precision bf16
```

The output contains accuracy, balanced accuracy, weighted F1, and ROC AUC. Binary AUC uses the positive-class score; multiclass AUC uses macro one-vs-one.
