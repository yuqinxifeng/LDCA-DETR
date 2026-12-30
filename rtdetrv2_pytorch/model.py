import copy
import json
from pathlib import Path

import torch

from .src.core import create, merge_config
from .src.zoo.rtdetr.rtdetr_postprocessor import RTDETRPostProcessor
from .src.nn.backbone.presnet import PResNet
from .src.zoo.rtdetr.ldc import LDC
from .src.zoo.rtdetr.bcaf import BCAF
from .src.zoo.rtdetr.hybrid_encoder import HybridEncoder
from .src.zoo.rtdetr.rtdetrv2_decoder import RTDETRTransformerv2
from .src.zoo.rtdetr.rtdetr import RTDETR
from .src.zoo.rtdetr.matcher import HungarianMatcher
from .src.zoo.rtdetr.rtdetrv2_criterion import DEIMCriterion


def config():
    return json.loads((Path(__file__).parent / "configs/ldca.json").read_text())


def build_model(cfg):
    backbone = PResNet(**copy.deepcopy(cfg["PResNet"]))
    enc = copy.deepcopy(cfg["HybridEncoder"])
    enc["b3_fusion"] = BCAF(**cfg["BCAF"])
    enc["eval_spatial_size"] = [640, 640]
    encoder = HybridEncoder(**enc)
    dec = copy.deepcopy(cfg["RTDETRTransformerv2"])
    dec.update(num_classes=cfg["num_classes"], eval_spatial_size=[640, 640])
    decoder = RTDETRTransformerv2(**dec)
    adapter = LDC(**cfg["LDC"])
    model = RTDETR(backbone, encoder, decoder, adapter)
    return model


def build_loss(cfg):
    return create(cfg["criterion"], merge_config(cfg, inplace=False, overwrite=False))


def postprocess(cfg):
    return RTDETRPostProcessor(
        num_classes=cfg["num_classes"],
        use_focal_loss=cfg["use_focal_loss"],
        **cfg["RTDETRPostProcessor"],
    )


def load_detector(path, device):
    cfg = config()
    model = build_model(cfg)
    weights = torch.load(path, map_location="cpu", weights_only=True)
    if "ema" in weights:
        weights = weights["ema"]["module"]
    elif "model" in weights:
        weights = weights["model"]
    model.load_state_dict(
        {k: v for k, v in weights.items() if not k.startswith("distill_projector.")}
    )
    return model.to(device).eval(), postprocess(cfg).to(device).eval()


def optimizer_for(model, lr):
    groups = {"norm": [], "a2": [], "other": []}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        key = (
            "a2"
            if name.startswith("a2_adapter.")
            else ("norm" if "norm" in name or "bn" in name else "other")
        )
        groups[key].append(p)
    return torch.optim.AdamW(
        [
            {"params": groups["norm"], "weight_decay": 0.0},
            {"params": groups["a2"], "weight_decay": 1e-4},
            {"params": groups["other"], "weight_decay": 1e-4},
        ],
        lr=lr,
        betas=(0.9, 0.999),
    )
