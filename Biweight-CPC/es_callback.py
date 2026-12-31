# Copyright (C) 2026 Wang Chenxu
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License version 3 as
# published by the Free Software Foundation.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
#
# SPDX-License-Identifier: GPL-3.0-only
# -*- coding: utf-8 -*-
import math

import pytorch_lightning as pl


class EarlyStopOnMetric(pl.Callback):

    def __init__(self, monitor, mode="max", patience=3, min_delta=1e-6, verbose=True):
        super().__init__()
        self.monitor = monitor
        self.mode = mode
        self.patience = max(1, int(patience))
        self.min_delta = float(min_delta)
        self.verbose = verbose
        self.best = None
        self.wait = 0
        self.stopped_epoch = 0

    def _better(self, cur):
        if self.best is None:
            return True
        if self.mode == "max":
            return cur > self.best + self.min_delta
        return cur < self.best - self.min_delta

    def on_validation_end(self, trainer, pl_module):
        if getattr(trainer, "sanity_checking", False) or \
                getattr(trainer, "running_sanity_check", False):
            return
        cur = trainer.callback_metrics.get(self.monitor)
        if cur is None:
            return
        cur = float(cur)
        if self._better(cur):
            self.best = cur
            self.wait = 0
        else:
            self.wait += 1
            if self.wait >= self.patience:
                self.stopped_epoch = int(trainer.current_epoch)
                if self.verbose:
                    print(f"[early-stop] {self.monitor}={self.best:.5f} 之后连续 "
                          f"{self.wait} 次验证未提升 → 停止训练（epoch {self.stopped_epoch}）")
                trainer.should_stop = True


def patience_in_checks(steps_patience, steps_per_epoch, val_check_interval=0):
    unit = val_check_interval if val_check_interval and val_check_interval > 0 else max(1, steps_per_epoch)
    return max(1, int(math.ceil(steps_patience / unit)))
