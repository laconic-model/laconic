# Core implementation notes

This stage covers LACONIC training, retrieval-data preparation, KEP checkpoint loading, and zero-shot evaluation. WSI linear-probe training is not included.

## Included components

1. OpenCLIP training with the LACONIC relational loss.
2. A directed, self-excluding High-affinity Relations Graph and Canonical Relational Similarity target.
3. Entropic Gromov-Wasserstein optimization through the Python Optimal Transport BAPG solver.
4. A unified anchor and unlabeled dataset with captions concatenated in retrieval-rank order.
5. UNI2-h feature extraction, sharded Arrow manifests, HDF5 feature storage, and batched FAISS retrieval.
6. KEP checkpoint key conversion.
7. FOV and MI-Zero WSI zero-shot evaluation.

## Training configuration

- caption neighbours: 32
- HRG neighbours: 5, excluding the diagonal
- spectral budget: 0.8 of the sum of absolute eigenvalues
- LACONIC weight: 1
- entropic GW epsilon: 0.05
- GW/Sinkhorn updates: 5
- initialization: OpenAI CLIP ViT-B/16
- epochs: 15
- global batch size: 4096
- learning rate: 1e-5
- weight decay: 0.1
- warmup ratio: 0.03
- precision: bfloat16
- image preprocessing: deterministic resize and center crop

## CUDA and memory behavior

- Similarity matrices, HRG construction, projection matrices, and GW costs use batched tensor operations.
- Distributed ranks form the global batch before HRG and CRS construction. The single-process path does not initialize a process group.
- `torch.linalg.eigh` runs in float32. CRS is cast back to the online relation dtype before GW optimization.
- POT receives PyTorch tensors directly, so BAPG and Sinkhorn operations remain on the tensor device. The factorized objective uses N x N products instead of an N^4 cost tensor.
- FAISS queries run in configurable batches, and feature extraction appends to HDF5 rather than holding the corpus in RAM.
- Arrow manifests are memory-mapped. Each DataLoader worker caches its active record batch.

## Dependency roles

- OpenCLIP provides the CLIP model and distributed training framework.
- POT provides the BAPG Gromov-Wasserstein solver.
- UNI2-h provides frozen retrieval features.
- FAISS provides nearest-neighbour indexing and retrieval.
- KEP checkpoint keys are handled by the adapter in `src/open_clip/factory.py`.
- Both ABMIL and ACMIL use the implementations from the ACMIL repository.

## Run sequence

1. Install `requirements.txt` and a FAISS build for the target server.
2. Follow `data_prepare/README.md` to create manifests, frozen features, and top-32 retrieval indices.
3. Set the input variables listed in the root `README.md`.
4. Run `bash scripts/train_laconic_b16.sh`.
5. Follow `evaluation/README.md` for FOV and WSI zero-shot evaluation.

## Static checks

Run from the repository root:

```bash
python -m compileall -q src data_prepare evaluation
ruff check --select E9,F821,F822,F823 src data_prepare evaluation
```
