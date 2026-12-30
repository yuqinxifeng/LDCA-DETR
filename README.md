# LDCA-DETR

PyTorch implementation of LDCA-DETR for large coal block detection on scraper conveyors.

## Dataset

[DsLMF+](https://doi.org/10.6084/m9.figshare.22654945.v1) · [LDCA-DETR split v1.0](https://github.com/yuqinxifeng/LDCA-DETR/releases/tag/dataset-v1.0) · [Quark Drive mirror](https://pan.quark.cn/s/a8451f07fb4d?pwd=aex4) (code: `aex4`) · [Sinatra coal v1](https://universe.roboflow.com/sinatra/coal-y3fzj-javxe/dataset/1)

Extract `DsLMF-Large-Coal.zip` in the project directory. The default configuration uses the curated DsLMF+ split (13,152 train, 1,707 validation and 2,886 test images). The COCO category ID for `large_coal` is 0.

```text
DsLMF-Large-Coal/
├── annotations/
│   ├── instances_train.json
│   ├── instances_val.json
│   └── instances_test.json
└── images/
    ├── train/
    ├── val/
    └── test/
```

## Installation

Python 3.10, PyTorch 2.4.1 and torchvision 0.19.1.

```bash
pip install -r requirements.txt
```

## Training

Place the [RT-DETRv2-S COCO checkpoint](https://github.com/lyuwenyu/RT-DETR/tree/main/rtdetrv2_pytorch) and the [DINOv3 ViT-B/16 LVD-1689M weights](https://github.com/facebookresearch/dinov3) in `weights/`. Set `--teacher-dir` to a local checkout of DINOv3.

```text
weights/
├── rtdetrv2_r18vd_120e_coco_rerun_48.1.pth
└── dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth
```

```bash
python train.py --data DsLMF-Large-Coal --teacher-dir ./dinov3 --device cuda:0
```

The command uses the one-epoch example in `rtdetrv2_pytorch/configs/train_example.json`. This example uses its own settings for a short run, separate from the paper experiments. Use `--train-config` to pass an alternative training JSON. The best validation AP50 checkpoint is saved to `runs/ldca/best.pth`. Only the student detector is needed for evaluation and inference.

## Evaluation

```bash
python val.py --weights runs/ldca/best.pth --split val
python val.py --weights runs/ldca/best.pth --split test
```

## Inference

```bash
python detect.py --weights runs/ldca/best.pth --source DsLMF-Large-Coal/images/test --conf 0.4
```

Use an image or a directory for `--source`. Results are written to `runs/detect/`. Use `--device cpu` for CPU inference.

## Acknowledgements

Built on [RT-DETR](https://github.com/lyuwenyu/RT-DETR), [DEIM](https://github.com/ShihuaHuang95/DEIM), [D-FINE](https://github.com/Peterande/D-FINE) and [DINOv3](https://github.com/facebookresearch/dinov3). The distillation implementation draws on [RT-DETRv4](https://arxiv.org/abs/2510.25257).
