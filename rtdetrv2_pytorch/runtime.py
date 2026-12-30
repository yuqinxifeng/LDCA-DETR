import math

import torch

from .src.optim.ema import ModelEMA
from .src.optim.lr_scheduler import FlatCosineLRScheduler


class TrainingState:
    def __init__(self, model, optimizer, cfg, batches, scaler, controller=None, autocast_enabled=True):
        self.model = model
        self.optimizer = optimizer
        self.scaler = scaler
        self.controller = controller
        self.ema = ModelEMA(model, decay=cfg["ema"]["decay"], warmups=cfg["ema"]["warmups"])
        self.flat = FlatCosineLRScheduler(
            optimizer,
            float(cfg["lr_gamma"]),
            batches,
            cfg["epoches"],
            cfg["warmup_iter"],
            cfg["flat_epoch"],
            cfg["no_aug_epoch"],
        )
        self.attempted = 0
        self.accepted = 0
        self.skipped = 0
        self.completed_epochs = 0
        self.batches = int(batches)
        self.autocast_enabled = bool(autocast_enabled)

    def attempt(self, criterion, images, targets, *, epoch, step):
        self.model.train()
        criterion.train()
        self.optimizer.zero_grad(set_to_none=True)
        global_step = epoch * self.batches + step
        if global_step != self.attempted:
            raise ValueError(f"Unexpected global step: {global_step} != {self.attempted}")

        device_type = images.device.type
        with torch.autocast(
            device_type=device_type, enabled=self.scaler.is_enabled() and self.autocast_enabled
        ):
            outputs = self.model(images, targets=targets)
        with torch.autocast(device_type=device_type, enabled=False):
            losses = criterion(outputs, targets, epoch=epoch, step=step, global_step=global_step)
        loss = sum(losses.values())
        if not math.isfinite(float(loss.detach())):
            raise FloatingPointError("Non-finite training loss")

        scale_before = float(self.scaler.get_scale())
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.optimizer)
        if self.controller is not None:
            self.controller.measure_unscaled(self.model)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 0.1)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        accepted = float(self.scaler.get_scale()) >= scale_before
        if self.controller is not None:
            self.controller.commit(accepted)
        self.optimizer.zero_grad(set_to_none=True)
        if accepted:
            self.accepted += 1
            self.ema.update(self.model)
        else:
            self.skipped += 1
        self.flat.step(global_step, self.optimizer)
        self.attempted += 1
        return loss.detach()

    def finish_epoch(self, epoch):
        if self.attempted != (epoch + 1) * self.batches:
            raise ValueError("Epoch ended early")
        row = self.controller.finish_epoch(epoch + 1) if self.controller is not None else None
        self.completed_epochs = epoch + 1
        return row
