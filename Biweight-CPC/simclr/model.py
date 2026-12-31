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

import torch
import torch.nn as nn
import torch.nn.functional as F

from ssl_aug import two_views
from ssl_backbone import XResNet1DFeatures


class Projection(nn.Module):

    def __init__(self, input_dim=512, hidden_dim=512, output_dim=16):
        super().__init__()
        self.output_dim = output_dim
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_dim, hidden_dim, bias=True),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim, bias=True),
        )

    def forward(self, x):
        return F.normalize(self.model(x), dim=1)


class SyncFunction(torch.autograd.Function):

    @staticmethod
    def forward(ctx, tensor):
        ctx.batch_size = tensor.shape[0]
        gathered = [torch.zeros_like(tensor) for _ in range(torch.distributed.get_world_size())]
        torch.distributed.all_gather(gathered, tensor)
        return torch.cat(gathered, 0)

    @staticmethod
    def backward(ctx, grad_output):
        grad_input = grad_output.clone()
        torch.distributed.all_reduce(grad_input, op=torch.distributed.ReduceOp.SUM, async_op=False)
        return grad_input[torch.distributed.get_rank() * ctx.batch_size:
                          (torch.distributed.get_rank() + 1) * ctx.batch_size]


def nt_xent_loss(out_1, out_2, temperature, eps=1e-6):
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        out_1_dist = SyncFunction.apply(out_1)
        out_2_dist = SyncFunction.apply(out_2)
    else:
        out_1_dist = out_1
        out_2_dist = out_2

    out = torch.cat([out_1, out_2], dim=0)
    out_dist = torch.cat([out_1_dist, out_2_dist], dim=0)

    cov = torch.mm(out, out_dist.t().contiguous())
    sim = torch.exp(cov / temperature)
    neg = sim.sum(dim=-1)
    row_sub = torch.Tensor(neg.shape).fill_(math.e).to(neg.device)
    neg = torch.clamp(neg - row_sub, min=eps)

    pos = torch.exp(torch.sum(out_1 * out_2, dim=-1) / temperature)
    pos = torch.cat([pos, pos], dim=0)
    return -torch.log(pos / (neg + eps)).mean()


def simclr_accuracy(zis, zjs, batch_size):
    with torch.no_grad():
        representations = torch.cat([zjs, zis], dim=0)
        similarity_matrix = torch.mm(representations, representations.t().contiguous())
        corrected = similarity_matrix - torch.eye(
            2 * batch_size, device=similarity_matrix.device, dtype=similarity_matrix.dtype)
        _, pred_indices = torch.max(corrected[:batch_size], dim=1)
        correct_indices = torch.arange(batch_size, device=pred_indices.device) + batch_size
        correct_preds = (pred_indices == correct_indices).sum()
    return correct_preds.float() / batch_size


class SimCLRModel(nn.Module):
    def __init__(self, input_channels=12, input_size=1000,
                 base_model="xresnet1d50", widen=1.0, out_dim=16,
                 proj_hidden=512, temperature=0.5,
                 crop_ratio=(0.5, 1.0), timeout_ratio=(0.2, 0.4),
                 num_classes=None, fusion_mode="simclr"):
        super().__init__()
        self.input_channels = int(input_channels)
        self.input_size = int(input_size)
        self.base_model = base_model
        self.out_dim = int(out_dim)
        self.temperature = float(temperature)
        self.crop_ratio = tuple(crop_ratio)
        self.timeout_ratio = tuple(timeout_ratio)
        self.num_classes = num_classes

        self.bidirectional = False
        self.fusion_mode = fusion_mode
        self.skip_encoder = False
        self.encoder_downsampling_factor = 1
        self._last = {}

        self.encoder = XResNet1DFeatures(base_model, widen, self.input_channels)
        self.encoder_output_dim = self.encoder.num_ftrs
        self.n_hidden = self.encoder.num_ftrs

        if num_classes is None:
            self.projection = Projection(self.encoder.num_ftrs, proj_hidden, self.out_dim)
        else:
            self.head = nn.Linear(self.encoder.num_ftrs, int(num_classes))

    def get_aux_report(self):
        return {k: float(v) for k, v in self._last.items()}

    def get_contrastive_loss(self):
        return torch.zeros((), device=next(self.parameters()).device)

    def forward(self, x, labels=None):
        if self.num_classes is None:
            raise RuntimeError("SimCLR 预训练模式用 cpc_loss()")
        return self.head(self.encoder(x))

    def _augment(self, x):
        return two_views(x, self.crop_ratio, self.timeout_ratio)

    def cpc_loss(self, x, **kw):
        v1, v2 = self._augment(x)
        h1 = self.encoder(v1)
        h2 = self.encoder(v2)
        z1 = self.projection(h1)
        z2 = self.projection(h2)
        loss = nt_xent_loss(z1, z2, self.temperature)
        acc = simclr_accuracy(z1, z2, z1.shape[0])
        with torch.no_grad():
            self._last = {
                "simclr_loss": float(loss.detach()),
                "simclr_acc": float(acc),
            }
        return loss, acc


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def describe_model(m):
    if isinstance(m, SimCLRModel):
        op = "SimCLR" if m.num_classes is None else "SimCLR-finetune"
        return (f"{op} {m.base_model} feat={m.encoder_output_dim} "
                f"temp={m.temperature:g} | 可训练 {count_params(m):,}")
    return type(m).__name__