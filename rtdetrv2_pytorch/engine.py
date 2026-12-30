import json
from pathlib import Path

import torch

from .src.core import create, merge_config
from .src.misc.dist_utils import setup_seed
from .evaluate import evaluate
from .masd import MASDLoss, WeightController
from .model import build_loss, build_model, config, optimizer_for, postprocess
from .runtime import TrainingState
from .teacher import FrozenDINOv3, install


def loader(cfg, root, split, workers):
    key = "train_dataloader" if split == "train" else "val_dataloader"
    conf = merge_config(cfg, inplace=False, overwrite=False)
    params = conf[key]
    params["dataset"].update(
        img_folder=str(Path(root) / "images" / split),
        ann_file=str(Path(root) / "annotations" / f"instances_{split}.json"),
    )
    params["num_workers"] = workers
    batch_size = params.pop("total_batch_size")
    result = create(key, conf, batch_size=batch_size)
    result.shuffle = cfg[key]["shuffle"]
    return result


def initialize(model, checkpoint):
    ckpt = Path(checkpoint)
    if not ckpt.is_file():
        raise FileNotFoundError(f"COCO checkpoint not found: {ckpt}")
    weights = torch.load(ckpt, map_location="cpu", weights_only=True)
    if "ema" in weights:
        weights = weights["ema"]["module"]
    elif "model" in weights:
        weights = weights["model"]
    matched = {
        k: weights[k]
        for k, v in model.state_dict().items()
        if k in weights and weights[k].shape == v.shape
    }
    if not matched:
        raise ValueError(f"No matching model parameters in {ckpt}")
    model.load_state_dict(matched, strict=False)
    return len(matched)


def validate(model, post, cfg, batches, device):
    evaluator = create(
        "evaluator", merge_config(cfg, inplace=False, overwrite=False), coco_gt=batches.dataset.coco
    )
    stats, _ = evaluate(model, post, batches, evaluator, device)
    ap, ap50, ap75 = stats["coco_eval_bbox"][:3]
    print(f"AP50 {ap50:.4f}  AP75 {ap75:.4f}  AP50-95 {ap:.4f}")
    return ap50


def train(data, coco, teacher_dir, teacher_weights, output, device, workers, train_config=None):
    profile = Path(train_config) if train_config else Path(__file__).parent / "configs/train_example.json"
    cfg = {**config(), **json.loads(profile.read_text(encoding="utf-8"))}
    device = torch.device(device)
    setup_seed(cfg["seed"])
    model = build_model(cfg)
    initialize(model, coco)
    primary = build_loss(cfg)
    teacher = FrozenDINOv3(teacher_dir, teacher_weights)
    install(model)
    model.to(device)
    controller = WeightController()
    criterion = MASDLoss(primary, teacher, controller).to(device)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg["seed"])
    batches = loader(cfg, data, "train", workers)
    val = loader(cfg, data, "val", workers)
    optimizer = optimizer_for(model, cfg["lr"])
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    state = TrainingState(model, optimizer, cfg, len(batches), scaler, controller)
    post = postprocess(cfg).to(device)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    best = -1
    for epoch in range(cfg["epoches"]):
        batches.set_epoch(epoch)
        for step, (images, targets) in enumerate(batches):
            images = images.to(device, non_blocking=True)
            targets = [
                {k: v.to(device) if torch.is_tensor(v) else v for k, v in t.items()}
                for t in targets
            ]
            criterion.prepare_batch(targets)
            loss = state.attempt(criterion, images, targets, epoch=epoch, step=step)
            if step % 100 == 0:
                print(f"Epoch {epoch + 1} [{step}/{len(batches)}] loss {loss.item():.4f}")
        state.finish_epoch(epoch)
        detector = state.ema.module
        ap50 = validate(detector, post, cfg, val, device)
        weights = {
            k: v for k, v in detector.state_dict().items() if not k.startswith("distill_projector.")
        }
        torch.save(weights, output / "last.pth")
        if ap50 > best:
            best = ap50
            torch.save(weights, output / "best.pth")
