# Copyright (C) INTELLINDUST INFORMATION TECHNOLOGY (SHENZHEN) CO., LTD. and all its affiliates.
# Modified for LDCA-DETR.
"""Official DEIM flat-cosine learning-rate schedule.

This module is a direct, dependency-free port of the DEIM scheduler.  The
solver calls it per optimizer iteration; it is intentionally not registered
as a PyTorch epoch scheduler because the official schedule is iteration based.
"""

import math
from functools import partial


def flat_cosine_schedule(total_iter, warmup_iter, flat_iter, no_aug_iter,
                         current_iter, init_lr, min_lr):
    if warmup_iter > 0 and current_iter <= warmup_iter:
        return init_lr * (current_iter / float(warmup_iter)) ** 2
    if current_iter <= flat_iter:
        return init_lr
    if current_iter >= total_iter - no_aug_iter:
        return min_lr
    denominator = total_iter - flat_iter - no_aug_iter
    if denominator <= 0:
        return min_lr
    cosine_decay = 0.5 * (1.0 + math.cos(
        math.pi * (current_iter - flat_iter) / denominator))
    return min_lr + (init_lr - min_lr) * cosine_decay


class FlatCosineLRScheduler:
    """DEIM's warmup-flat-cosine schedule, applied per optimizer iteration."""

    def __init__(self, optimizer, lr_gamma, iter_per_epoch, total_epochs,
                 warmup_iter, flat_epochs, no_aug_epochs):
        self.optimizer = optimizer
        self.base_lrs = [group.get('initial_lr', group['lr'])
                         for group in optimizer.param_groups]
        self.min_lrs = [base_lr * lr_gamma for base_lr in self.base_lrs]
        self.total_iter = int(iter_per_epoch * total_epochs)
        self.warmup_iter = int(warmup_iter)
        self.flat_iter = int(iter_per_epoch * flat_epochs)
        self.no_aug_iter = int(iter_per_epoch * no_aug_epochs)
        self.last_iter = -1
        self.lr_func = partial(flat_cosine_schedule, self.total_iter,
                               self.warmup_iter, self.flat_iter,
                               self.no_aug_iter)

    def step(self, current_iter=None, optimizer=None):
        if optimizer is not None:
            self.optimizer = optimizer
        if current_iter is None:
            current_iter = self.last_iter + 1
        self.last_iter = int(current_iter)
        for i, group in enumerate(self.optimizer.param_groups):
            group['lr'] = self.lr_func(self.last_iter,
                                       self.base_lrs[i], self.min_lrs[i])
        return self.optimizer

    def state_dict(self):
        return {
            'total_iter': self.total_iter,
            'warmup_iter': self.warmup_iter,
            'flat_iter': self.flat_iter,
            'no_aug_iter': self.no_aug_iter,
            'last_iter': self.last_iter,
        }

    def load_state_dict(self, state_dict):
        self.total_iter = state_dict['total_iter']
        self.warmup_iter = state_dict['warmup_iter']
        self.flat_iter = state_dict['flat_iter']
        self.no_aug_iter = state_dict['no_aug_iter']
        self.last_iter = state_dict['last_iter']
