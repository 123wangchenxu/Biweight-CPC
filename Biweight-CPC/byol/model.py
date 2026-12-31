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
import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ssl_aug import two_views
from ssl_backbone import XResNet1DFeatures


class MLP(nn.Module):

    def __init__(self, input_dim=512, hidden_size=512, output_dim=16):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_size, bias=False),
            nn.BatchNorm1d(hidden_size),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_size, output_dim, bias=True),
        )

    def forward(self, x):
        return self.model(x)


class SiameseArm(nn.Module):

    def __init__(self, encoder, out_dim=16, hidden_size=512):
        super().__init__()
        self.encoder = encoder
        projector_dim = encoder.num_ftrs      
        self.projector = MLP(projector_dim, hidden_size, out_dim)
        self.predictor = MLP(out_dim, hidden_size, out_dim)

    def forward(self, x):
        y = self.encoder(x)
        y = y.view(y.size(0), -1)
        z = self.projector(y)
        h = self.predictor(z)
        return y, z, h


class BYOLModel(nn.Module):
    def __init__(self, input_channels=12, input_size=1000,
                 base_model="xresnet1d50", widen=1.0,
                 out_dim=16, hidden_size=512, initial_tau=0.996,
                 crop_ratio=(0.5, 1.0), timeout_ratio=(0.2, 0.4),
                 num_classes=None, fusion_mode="byol"):
        super().__init__()
        self.input_channels = int(input_channels)
        self.input_size = int(input_size)
        self.base_model = base_model
        self.out_dim = int(out_dim)
        self.initial_tau = float(initial_tau)
        self.crop_ratio = tuple(crop_ratio)
        self.timeout_ratio = tuple(timeout_ratio)
        self.num_classes = num_classes

        self.bidirectional = False
        self.fusion_mode = fusion_mode
        self.skip_encoder = False
        self.encoder_downsampling_factor = 1
        self._last = {}

        if num_classes is None:
            self.online_network = SiameseArm(
                XResNet1DFeatures(base_model, widen, self.input_channels),
                out_dim=out_dim, hidden_size=hidden_size)
            self.target_network = copy.deepcopy(self.online_network)
            for p in self.target_network.parameters():
                p.requires_grad_(False)
            feat = self.online_network.encoder.num_ftrs
        else:
            self.encoder = XResNet1DFeatures(base_model, widen, self.input_channels)
            self.head = nn.Linear(self.encoder.num_ftrs, int(num_classes))
            feat = self.encoder.num_ftrs

        self.encoder_output_dim = feat
        self.n_hidden = feat

    def get_aux_report(self):
        return {k: float(v) for k, v in self._last.items()}

    def get_contrastive_loss(self):
        return torch.zeros((), device=next(self.parameters()).device)

    def forward(self, x, labels=None):
        if self.num_classes is None:
            raise RuntimeError("BYOL 预训练模式错误")
        return self.head(self.encoder(x))

    @staticmethod
    def cosine_similarity(a, b):
        a = F.normalize(a, dim=-1)
        b = F.normalize(b, dim=-1)
        return (a * b).sum(-1).mean()

    @torch.no_grad()
    def update_ema(self, tau):
        for (name, online_p), (_, target_p) in zip(
                self.online_network.named_parameters(),
                self.target_network.named_parameters()):
            if "weight" in name:
                target_p.data = tau * target_p.data + (1.0 - tau) * online_p.data
        self._last["ema_tau"] = float(tau)

    def cpc_loss(self, x, **kw):
        v1, v2 = two_views(x, self.crop_ratio, self.timeout_ratio)
        y1, z1, h1 = self.online_network(v1)
        with torch.no_grad():
            y2, z2, h2 = self.target_network(v2)
        loss_a = -2.0 * self.cosine_similarity(h1, z2)

        y1, z1, h1 = self.online_network(v2)
        with torch.no_grad():
            y2, z2, h2 = self.target_network(v1)
        loss_b = -2.0 * self.cosine_similarity(h1, z2)

        loss = loss_a + loss_b
        with torch.no_grad():
            self._last.update({
                "byol_loss": float(loss.detach()),
                "cos": float((-0.25 * loss).detach()),
            })
        return loss, (-0.25 * loss).detach()


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def describe_model(m):
    if isinstance(m, BYOLModel):
        op = "BYOL" if m.num_classes is None else "BYOL-finetune"
        return (f"{op} {m.base_model} feat={m.encoder_output_dim} "
                f"tau0={m.initial_tau:g} | 可训练 {count_params(m):,}")
    return type(m).__name__