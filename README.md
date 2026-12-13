# LACONIC

LACONIC (Low-frequency grAph-induced CanONIcal CLIP) - A training framework that enhances standard CLIP models by incorporating low-frequency graph information from auxiliary visual features.

The implemented LACONIC regularization loss can be found as `GESSLossPartialUB` in `src/open_clip/loss_gess.py`.

## Requirements

- Python 3.10+
- PyTorch 2.0+
- HuggingFace Transformers

Install the core training dependencies:

```bash
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

Development checks use `requirements-dev.txt`. Data preparation and evaluation have their additional requirements in `requirements-data.txt` and `requirements-evaluation.txt`. FAISS should be installed according to the CUDA and PyTorch versions on the server.

## Project Structure

```text
laconic/
├── src/
│   ├── open_clip/
│   │   ├── model.py
│   │   ├── factory.py
│   │   ├── loss.py
│   │   ├── loss_gess.py
│   │   ├── tokenizer.py
│   │   └── ...
│   └── training/
│       ├── main.py
│       ├── train.py
│       ├── data.py
│       ├── laconic_data.py
│       ├── params.py
│       └── ...
├── data_prepare/
├── evaluation/
├── scripts/
│   └── train_laconic_b16.sh
├── docs/stages/core-reconstruction/
├── sglang/
├── requirements.txt
└── README.md
```

The `sglang` folder contains only the key model and config overrides required for Placonic-VLM.

## Overview

LACONIC enhances standard CLIP training by:

1. **Low-frequency graph & similarity-based retrieval** - Finds relevant images using similarity and co-occurrence statistics
2. **Gromov-Wasserstein alignment** - Aligns visual features with target concepts

For each image from the unlabeled set, frozen UNI2-h features retrieve 32 captions from the captioned set. The same features are used to build a batch-local High-affinity Relations Graph (HRG). Its low-frequency subspace gives the Canonical Relational Similarity (CRS) target for image and text relations.

## Data Preparation

### 1. Base Dataset

Prepare a CSV file with image paths and captions:

```csv
filepath,caption
/data/image_001.jpg,A cat sitting on a mat
/data/image_002.jpg,A dog running in a park
/data/image_003.jpg,A bird flying in the sky
```

The captioned manifest requires both `filepath` and `caption`. The unlabeled manifest requires only `filepath`.

### 2. Retrieval Data

Follow `data_prepare/README.md` to prepare:

- memory-mapped Arrow manifests for large CSV collections;
- UNI2-h features for the captioned manifest;
- UNI2-h features for the unlabeled manifest;
- a rank-preserving `top_k_indices` HDF5 dataset with at least 32 columns.

Captioned and unlabeled rows share one training index space. Retrieved captions are concatenated in FAISS rank order.

## Training

### Basic LACONIC Training

Train with low-frequency graph retrieval and Gromov-Wasserstein alignment. First set the input paths:

```bash
export ANCHOR_MANIFEST=...
export ANCHOR_IMAGE_ROOT=...
export ANCHOR_FEATURES=...
export UNLABELED_MANIFEST=...
export UNLABELED_IMAGE_ROOT=...
export UNLABELED_FEATURES=...
export TOPK_H5=...
export OPENAI_CLIP_CHECKPOINT=...
```

Then run:

```bash
bash scripts/train_laconic_b16.sh
```

The script uses OpenAI CLIP ViT-B/16, 15 epochs, global batch 4096, learning rate 1e-5, weight decay 0.1, constant scheduling, a 0.03 warmup ratio, bfloat16, `kcap=32`, `kHRG=5`, `tau=0.8`, `lambda=1`, and five BAPG/Sinkhorn updates with GW epsilon 0.05.

CRS uses the physical distributed global batch. Gradient accumulation is not supported because it changes the batch-local graph.

## Parameters

| Parameter | Description | Core Recipe |
|-----------|-------------|-------------|
| `--dataset-type` | Dataset type | `csv` |
| `--model` | Model architecture | `ViT-B-16` |
| `--pretrained` | OpenAI CLIP initialization | Required |
| `--epochs` | Number of training epochs | `15` |
| `--batch-size` | Training batch size per process | `512` |
| `--lr` | Learning rate | `1e-5` |
| `--lr-scheduler` | Learning rate scheduler | `const` |
| `--beta1` | Adam beta 1 | `0.9` |
| `--beta2` | Adam beta 2 | `0.98` |
| `--wd` | Weight decay | `0.1` |
| `--eps` | Adam epsilon | `1e-6` |
| `--warmup-ratio` | Warmup ratio | `0.03` |
| `--workers` | Number of data loading workers | `8` |
| `--precision` | Training precision | `amp_bfloat16` |
| `--gather-with-grad` | Gather gradients for distributed training | Enabled |
| `--laconic` | Enable LACONIC training | Enabled |
| `--laconic-image-manifest` | Unlabeled image manifest | Required |
| `--laconic-topk-h5` | HDF5 file containing top-k indices | Required |
| `--laconic-image-prefix` | Unlabeled image directory prefix | Required by the launcher |
| `--assist-feature-h5` | Frozen features for unlabeled images | Required |
| `--assist-feature-h5-image-text-pairs` | Frozen features for captioned images | Required |
| `--laconic-caption-neighbors` | Number of retrieved captions | `32` |
| `--laconic-hrg-k` | Number of HRG neighbours | `5` |
| `--laconic-tau` | Spectral budget | `0.8` |
| `--laconic-lambda` | LACONIC loss weight | `1` |
| `--laconic-gw-epsilon` | Entropic GW epsilon | `0.05` |
| `--laconic-gw-iterations` | BAPG/Sinkhorn updates | `5` |
| `--report-to wandb` | Enable W&B logging | Optional |

## CUDA GW Implementation

The Gromov-Wasserstein loss uses the single-loop BAPG solver in Python Optimal Transport. POT receives PyTorch tensors directly, so its matrix operations and Sinkhorn projections run on CUDA when the model tensors are on CUDA. The factorized calculation uses N x N matrix products and does not create an N^4 cost tensor.

The HRG, cosine relations, projector, and CRS also use batched tensor operations. The symmetric eigendecomposition runs in float32, and CRS is converted back to the online relation dtype before GW optimization.

## KEP Compatibility

`ViT-B-16-KEP` and `ViT-B-32-KEP` support KEP-style checkpoint keys. The adapter removes the pretraining-only knowledge teacher and maps the text and projection keys used by the downstream model.

## Loading Guide for Placonic-VLM

To load the Placonic-VLM, follow these steps:

1. **Prerequisites**: Obtain the following packages:

   - sglang
   - xtuner
   - xtuner.pallava (from PA-LLAVA (LINKS REMOVED DUE TO THE LIMITATIONS FROM AAAI))

2. **Installation**: Copy the files from the `sglang` folder in this repository to the corresponding location in your sglang installation.

3. **Launch Server**: Run the following command to start the server:

   ```bash
   python3 -u -m sglang.launch_server --model-path /your/placonic/vlm/path --trust-remote-code --attention-backend triton --dtype bfloat16 --port 9999 --host 0.0.0.0
   ```

## Evaluation

`evaluation/README.md` gives the FOV and MI-Zero WSI zero-shot workflows. The WSI evaluator uses class-wise top-100 patch-logit pooling and reads HDF5 features in CUDA-sized chunks.

For WSI-level supervised evaluation, both ABMIL and ACMIL use the implementations provided by the ACMIL repository.

## Notes

- Replace all placeholder paths with your actual data paths.
- Adjust batch size based on your GPU memory while keeping the physical global batch required by CRS.
- Use `amp_bfloat16` on GPUs with bfloat16 support. Use fp16 on GPUs without bfloat16 support.
- `--warmup-ratio` is a fraction of total steps. The older `--warmup` option is measured in steps.

## External Software and Models

- OpenCLIP (LINKS REMOVED DUE TO THE LIMITATIONS FROM AAAI): base CLIP model and distributed training framework.
- UNI2-h (LINKS REMOVED DUE TO THE LIMITATIONS FROM AAAI): frozen pathology retrieval encoder.
- FAISS (LINKS REMOVED DUE TO THE LIMITATIONS FROM AAAI): exact nearest-neighbour caption retrieval.
- POT (LINKS REMOVED DUE TO THE LIMITATIONS FROM AAAI): CUDA-capable entropic Gromov-Wasserstein/Sinkhorn solver through its PyTorch backend.
- KEP (LINKS REMOVED DUE TO THE LIMITATIONS FROM AAAI): checkpoint architecture reference.
- MI-Zero (LINKS REMOVED DUE TO THE LIMITATIONS FROM AAAI): WSI zero-shot evaluation protocol.
- ACMIL (LINKS REMOVED DUE TO THE LIMITATIONS FROM AAAI): both ACMIL and ABMIL WSI evaluation implementations used by this project.

## Citation

This implementation is highly relied on open-clip. Please cite:

```bibtex
@inproceedings{schuhmann2022laionb,
  title={{LAION}-5B: An open large-scale dataset for training next generation image-text models},
  author={Christoph Schuhmann and
          Romain Beaumont and
          Richard Vencu and
          Cade W Gordon and
          Ross Wightman and
          Mehdi Cherti and
          Theo Coombes and
          Aarush Katta and
          Clayton Mullis and
          Mitchell Wortsman and
          Patrick Schramowski and
          Srivatsa R Kundurthy and
          Katherine Crowson and
          Ludwig Schmidt and
          Robert Kaczmarczyk and
          Jenia Jitsev},
  booktitle={Thirty-sixth Conference on Neural Information Processing Systems Datasets and Benchmarks Track},
  year={2022}
}
@inproceedings{Radford2021LearningTV,
  title={Learning Transferable Visual Models From Natural Language Supervision},
  author={Alec Radford and Jong Wook Kim and Chris Hallacy and A. Ramesh and Gabriel Goh and Sandhini Agarwal and Girish Sastry and Amanda Askell and Pamela Mishkin and Jack Clark and Gretchen Krueger and Ilya Sutskever},
  booktitle={ICML},
  year={2021}
}
@inproceedings{cherti2023reproducible,
  title={Reproducible scaling laws for contrastive language-image learning},
  author={Cherti, Mehdi and Beaumont, Romain and Wightman, Ross and Wortsman, Mitchell and Ilharco, Gabriel and Gordon, Cade and Schuhmann, Christoph and Schmidt, Ludwig and Jitsev, Jenia},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={2818--2829},
  year={2023}
}
@software{ilharco_gabriel_2021_5143773,
  author       = {Ilharco, Gabriel and
                  Wortsman, Mitchell and
                  Wightman, Ross and
                  Gordon, Cade and
                  Carlini, Nicholas and
                  Taori, Rohan and
                  Dave, Achal and
                  Shankar, Vaishaal and
                  Namkoong, Hongseok and
                  Miller, John and
                  Hajishirzi, Hannaneh and
                  Farhadi, Ali and
                  Schmidt, Ludwig},
  title        = {OpenCLIP},
  month        = jul,
  year         = 2021,
  note         = {If you use this software, please cite it as below.},
  publisher    = {Zenodo},
  version      = {0.1},
  doi          = {10.5281/zenodo.5143773}
}
```
