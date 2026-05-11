# SAM3SLS

A semantic segmentation framework built on [SAM3](https://github.com/facebookresearch/sam3), combining a SAM3 image encoder with a SegFormer MLP decode head for binary segmentation tasks.

---

## Requirements

- Python 3.10
- CUDA 12.1
- PyTorch 2.3.0

---

## Installation

### 1. Create Conda Environment

```bash
conda create -n sam3sls python=3.10
conda activate sam3sls
```

### 2. Install PyTorch

```bash
pip install torch==2.3.0 torchvision==0.18.0 torchaudio==2.3.0 \
    --index-url https://download.pytorch.org/whl/cu121
```

### 3. Install Project Dependencies

```bash
pip install -r requirements.txt
```

### 4. Install the SAM3 Package

```bash
cd models
pip install -e .
cd ..
```

### 5. Install Additional Dependencies

```bash
pip install einops decord pycocotools numba python-rapidjson \
    hydra-core submitit tensorboard zstandard scipy \
    torchmetrics fvcore fairscale scikit-image \
    psutil pandas open-clip-torch
```

---

## Pretrained Weights

Download the SAM3 checkpoint from the [official repository](https://github.com/facebookresearch/sam3) and place it at:

```
checkpoints/sam3.pt
```

---

## Project Structure

```
SAM3SLS/
├── configs/          # Training/evaluation YAML configs
├── checkpoints/      # Pretrained weights (sam3.pt)
├── datasets/         # Dataset loaders and transforms
├── models/           # SAM3 package and model definitions
│   └── sam_segformer.py
├── train.py          # Training script
├── test.py           # Inference and evaluation script
├── calc_metrics.py   # Standalone metrics computation
├── utils.py          # Utility functions
├── train.sh          # Training launch script
└── test.sh           # Inference launch script
```

---

## Model

The segmentation model is registered in `models/__init__.py` and uses the SegFormer decode head on top of the SAM3 image encoder:

```python
from . import sam_segformer
```

---

## Training

Edit `configs/sam-vit-l.yaml` to set your dataset paths and hyperparameters, then run:

```bash
bash train.sh
```

This launches distributed training on a single node with one GPU:

```bash
CUDA_VISIBLE_DEVICES=0 python -m torch.distributed.run \
    --nnodes 1 --nproc_per_node 1 \
    train.py --config configs/sam-vit-l.yaml
```

Checkpoints are saved under `save/`.

---

## Inference

```bash
bash test.sh
```

Or manually:

```bash
python test.py \
  --config configs/sam-vit-l.yaml \
  --model save/<run_name>/model_epoch_best.pth \
  --save_path results/<output_dir>
```

Prediction masks are saved to `results/<output_dir>/pred/`. A metrics summary file is also written to the output directory.

---

## Evaluation

To compute segmentation metrics (Dice, IoU) on saved predictions:

```bash
python calc_metrics.py
```

---

## Acknowledgements

This project is built upon the excellent work of [SAM3](https://github.com/facebookresearch/sam3) and [SAM3Adapter](https://github.com/tianrun-chen/SAM-Adapter-PyTorch/tree/SAM3-Adapter). We sincerely thank the authors for making their code and models publicly available.