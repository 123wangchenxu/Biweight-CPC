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
import torch


def random_resized_crop(x, ratio_range=(0.5, 1.0)):
    """x: (B, C, T) -> (B, C, T)。"""
    b, c, t = x.shape
    if t < 2:
        return x
    lo, hi = float(ratio_range[0]), float(ratio_range[1])
    ratio = torch.empty(b, device=x.device).uniform_(lo, hi)
    lengths = (ratio * t).long().clamp_(min=2, max=t)
    # 官方 TRandomCrop: start = randint(0, T-L-1)（L=T 时 start=0）
    limit = (t - lengths).clamp_(min=1)
    starts = (torch.rand(b, device=x.device) * limit.float()).long()

    pos = torch.arange(t, device=x.device, dtype=torch.float32).unsqueeze(0)  # (1,T)
    src = pos * ((lengths - 1).float() / max(1, t - 1)).unsqueeze(1)         # (B,T)
    i0 = src.floor().long()
    i1 = torch.minimum((i0 + 1).clamp_(max=t - 1), (lengths - 1).unsqueeze(1))
    w = (src - i0.float()).unsqueeze(1)                                      # (B,1,T)

    base = starts.unsqueeze(1)
    idx0 = (base + i0).unsqueeze(1).expand(-1, c, -1)
    idx1 = (base + i1).unsqueeze(1).expand(-1, c, -1)
    x0 = torch.gather(x, 2, idx0)
    x1 = torch.gather(x, 2, idx1)
    return x0 * (1.0 - w) + x1 * w


def time_out(x, ratio_range=(0.2, 0.4)):
    """x: (B, C, T) -> (B, C, T)，随机连续片段置 0。"""
    b, c, t = x.shape
    lo, hi = float(ratio_range[0]), float(ratio_range[1])
    ratio = torch.empty(b, device=x.device).uniform_(lo, hi)
    lengths = (ratio * t).long().clamp_(min=0, max=max(0, t - 1))
    # 官方 TTimeOut: start = randint(0, T-L-1)
    limit = (t - lengths).clamp_(min=1)
    starts = (torch.rand(b, device=x.device) * limit.float()).long()
    grid = torch.arange(t, device=x.device).unsqueeze(0)
    mask = (grid >= starts.unsqueeze(1)) & (grid < (starts + lengths).unsqueeze(1))
    return x.masked_fill(mask.unsqueeze(1), 0.0)


def two_views(x, crop_ratio=(0.5, 1.0), timeout_ratio=(0.2, 0.4)):
    """对同一个 batch 做两次独立的随机增强，返回 (view1, view2)。"""
    v1 = time_out(random_resized_crop(x, crop_ratio), timeout_ratio)
    v2 = time_out(random_resized_crop(x, crop_ratio), timeout_ratio)
    return v1, v2
