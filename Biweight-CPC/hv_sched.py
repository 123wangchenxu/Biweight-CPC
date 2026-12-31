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

from torch.optim.lr_scheduler import LambdaLR


class OfficialSched(LambdaLR):

    def __init__(self, opt, warm, total, lr_start, lr_peak, lr_end,
                 wd_start, wd_end, no_decay_flags):
        self.warm = max(1, int(warm))
        self.total = max(int(total), self.warm + 1)
        self.lr_start, self.lr_peak, self.lr_end = lr_start, lr_peak, lr_end
        self.wd_start, self.wd_end = wd_start, wd_end
        self.nd = list(no_decay_flags)

 
        for g in opt.param_groups:
            g["lr"] = lr_peak
        super().__init__(opt, lr_lambda=self._factor, last_epoch=-1)


    def _lr_at(self, t):
        if t < self.warm:                       
            return self.lr_start + (self.lr_peak - self.lr_start) * (t + 1) / self.warm
        p = min(1.0, (t - self.warm) / max(1, self.total - self.warm))
        return self.lr_end + 0.5 * (self.lr_peak - self.lr_end) * (1.0 + math.cos(math.pi * p))

    def _factor(self, t):
        if not self.lr_peak:
            return 0.0
        return self._lr_at(t) / self.lr_peak

    def _wd_at(self, t):
        p = min(1.0, t / max(1, self.total))
        return self.wd_start + 0.5 * (self.wd_end - self.wd_start) * (1.0 - math.cos(math.pi * p))

    def _apply_wd(self):
        wd = self._wd_at(max(0, self.last_epoch))
        for i, g in enumerate(self.optimizer.param_groups):
            g["weight_decay"] = 0.0 if (i < len(self.nd) and self.nd[i]) else wd


    def step(self, epoch=None):
        super().step(epoch)
        self._apply_wd()

    @property
    def current_wd(self):
        return self._wd_at(max(0, self.last_epoch))