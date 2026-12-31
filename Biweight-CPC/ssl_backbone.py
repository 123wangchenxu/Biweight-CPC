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
import torch.nn as nn

try:
    from models.xresnet1d import xresnet1d50, xresnet1d101
except ImportError:
    from clinical_ts.xresnet1d import xresnet1d50, xresnet1d101

_BACKBONES = {
    "xresnet1d50": xresnet1d50,
    "xresnet1d101": xresnet1d101,
}


class XResNet1DFeatures(nn.Module):
    def __init__(self, base_model="xresnet1d50", widen=1.0, input_channels=12):
        super().__init__()
        if base_model not in _BACKBONES:
            raise ValueError(
                f"未知 backbone '{base_model}'，可选: {sorted(_BACKBONES)}")
        resnet = _BACKBONES[base_model](widen=float(widen))
        modules = list(resnet.children())
        self.features = nn.Sequential(*modules[:-1], modules[-1][0])
        self.num_ftrs = int(resnet[-1][-1].in_features)
        self.features[0][0] = nn.Conv1d(
            int(input_channels), 32, kernel_size=5, stride=2, padding=2)

    def forward(self, x):
        h = self.features(x)          # (B, num_ftrs, 1)
        return h.flatten(1)           # (B, num_ftrs)
