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
import importlib
import math
import os

import torch
from torch import nn

BASE_MODULE = os.environ.get("CPC_BASE_MODULE", "main_cpc_lightning_final")
base = importlib.import_module(BASE_MODULE)

from hv_sched import OfficialSched
from byol.model import BYOLModel, describe_model

__all__ = ["base", "LightningBYOL", "add_byol_args", "build_byol_model"]


class LightningBYOL(base.LightningCPC):
    def __init__(self, hparams):
        hp = _copy_ns(hparams)
        hp.fusion = "concat"

        super().__init__(hp)
        try:
            base_nc = self.model_cpc.num_classes
        except Exception:
            base_nc = None
        n_cls = _resolve_num_classes(self.hparams, base_nc)
        self.model_cpc = build_byol_model(self.hparams, num_classes=n_cls)
        self._contrast_two_stage = False
        self._contrast_stage = 0

        if self.hparams.finetune and (self.hparams.linear_eval
                                      or self.hparams.train_head_only):
            for p in self.model_cpc.parameters():
                p.requires_grad_(False)
            for p in self.model_cpc.head.parameters():
                p.requires_grad_(True)
            print("[byol] 线性探针：只训练 head")

        print(f"[byol] {describe_model(self.model_cpc)}")
        self._print_parity_snapshot()

    def on_train_start(self):
        if not self.hparams.finetune:
            return
        itos = getattr(self, "lbl_itos", None)
        if itos is None:
            return
        n_real, n_head = len(itos), int(self.model_cpc.num_classes)
        if n_real != n_head:
            raise SystemExit(
                f"[byol] 类别数不一致：数据里有 {n_real} 类（lbl_itos）")

    def _print_parity_snapshot(self):
        hp = self.hparams
        print("[parity] 共享参数快照:"
              f" data={hp.data}"
              f" input_size={hp.input_size}"
              f" batch_size={hp.batch_size}"
              f" lr={hp.lr}"
              f" epochs={hp.epochs}"
              f" seed={getattr(hp, 'seed', '?')}"
              f" wd={hp.weight_decay}"
              f" accumulate={hp.accumulate}"
              f" precision={hp.precision}"
              f" normalize={hp.normalize}")

    def _steps_per_epoch(self):
        n = getattr(self, "train_dataset", None)
        acc = max(1, int(getattr(self.hparams, "accumulate", 1) or 1))
        if n is None:
            return 100
        return max(1, (len(n) // int(self.hparams.batch_size)) // acc)

    def _total_steps(self):
        return max(1, self._steps_per_epoch() * int(self.hparams.epochs))

    def configure_optimizers(self):
        hp, m = self.hparams, self.model_cpc
        if hp.finetune:
            return self._configure_finetune_optimizer(hp, m)

        if int(getattr(hp, "byol_official_hparams", 1)) != 1:
            trainable = [p for p in m.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(trainable, lr=self.lr,
                                    weight_decay=hp.weight_decay)
            print(f"[byol] 统一超参模式：AdamW lr={self.lr:g} "
                  f"wd={hp.weight_decay:g} 常数 lr")
            return opt

        wd = float(getattr(hp, "byol_weight_decay", 1e-5))
        trainable = [p for p in m.parameters() if p.requires_grad]

        eff = float(hp.batch_size) * max(1, int(getattr(hp, "accumulate", 1) or 1))
        ref = float(getattr(hp, "byol_ref_batch", 8192))
        lr_scale = float(getattr(hp, "byol_lr_scale", 1.0))
        if ref > 0:
            scale = (eff / ref) ** 0.5 * lr_scale
            scale_note = f"sqrt({eff:g}/{ref:g}) × {lr_scale:g}"
        else:
            scale = lr_scale
            scale_note = f"不缩放 × {lr_scale:g}"
        lr = float(getattr(hp, "byol_lr", 0.00229)) * scale
        total_epochs = int(hp.epochs)
        warm = max(1, min(int(round(float(getattr(hp, "byol_warmup_epochs", 10)))), total_epochs))

        opt = torch.optim.Adam([{"params": trainable, "weight_decay": wd}], lr=lr)
        sched = OfficialSched(
            opt, warm=warm, total=total_epochs,
            lr_start=0.0, lr_peak=lr, lr_end=0.0,
            wd_start=wd, wd_end=wd, no_decay_flags=[False])
        return {"optimizer": opt,
                "lr_scheduler": {"scheduler": sched, "interval": "epoch"}}

    def _configure_finetune_optimizer(self, hp, m):
        if int(getattr(hp, "byol_official_hparams", 1)) != 1:
            trainable = [p for p in m.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(trainable, lr=self.lr,
                                    weight_decay=hp.weight_decay)
            return opt

        wd = float(getattr(hp, "byol_ft_wd", 1e-1))
        if hp.linear_eval or hp.train_head_only:
            params = [p for p in m.head.parameters() if p.requires_grad]
            lr = float(getattr(hp, "byol_head_lr", 8e-3)) * (float(hp.batch_size) / 256.0)
        else:
            params = [p for p in m.parameters() if p.requires_grad]
            lr = float(getattr(hp, "byol_ft_lr", 1e-2))
        return torch.optim.AdamW(params, lr=lr, weight_decay=wd)

    # ------------------------------------------------------------------ EMA
    def on_train_batch_end(self, outputs, batch, batch_idx, *args, **kwargs):
        m = self.model_cpc
        if not (isinstance(m, BYOLModel) and m.num_classes is None):
            return
        acc = max(1, int(getattr(self.hparams, "accumulate", 1) or 1))
        if (batch_idx + 1) % acc != 0:
            return
        total = self._total_steps()
        tau = 1.0 - (1.0 - m.initial_tau) * (
            math.cos(math.pi * self.global_step / max(1, total)) + 1.0) / 2.0
        m.update_ema(tau)
        try:
            self.log("ema_tau", float(tau), prog_bar=False)
        except Exception:
            pass

    # ------------------------------------------------------------------ 权重加载
    def load_weights_from_checkpoint(self, checkpoint):
        ckpt = torch.load(checkpoint, map_location="cpu")
        sd = ckpt.get("state_dict", ckpt)
        cur = self.state_dict()
        new, skipped = {}, 0
        for k, v in sd.items():
            nk = k
            if ".online_network.encoder." in k:
                nk = k.replace(".online_network.encoder.", ".encoder.")
            if nk not in cur:
                if k in cur:
                    nk = k
                else:
                    skipped += 1
                    continue
            if cur[nk].shape == v.shape:
                new[nk] = v
            else:
                skipped += 1
        cur.update(new)
        self.load_state_dict(cur)
        miss = [k for k in cur if k not in new and ".head." not in k]
        
    def validation_epoch_end(self, outputs_all):
        if not self.hparams.finetune:
            return
        super().validation_epoch_end(outputs_all)

    def on_train_epoch_end(self, *args, **kwargs):
        if self.hparams.finetune:
            return
        m = self.model_cpc
        if not (isinstance(m, BYOLModel) and m.num_classes is None):
            return
        try:
            rep = m.get_aux_report()
            if rep:
                print("[byol] epoch", self.current_epoch, " ",
                      "  ".join(f"{k}={v:.4f}" for k, v in rep.items()))
        except Exception as e:
            print(f"[byol] 报告读取失败（忽略）：{e}")


# ==============================================================================
def _resolve_num_classes(hp, base_nc):
    if not hp.finetune:
        return None
    explicit = int(getattr(hp, "num_classes", 0) or 0)
    if explicit > 0:
        print(f"[byol] num_classes={explicit}（来自 --num-classes）")
        return explicit
    if base_nc:
        print(f"[byol] num_classes={base_nc}（沿用基类对 "
              f"--finetune-dataset={hp.finetune_dataset} 的映射）")
        return int(base_nc)
    raise SystemExit(
        f"[byol] 基类里没有 --finetune-dataset={hp.finetune_dataset} 的类别数映射")


def build_byol_model(hp, num_classes=None):
    return BYOLModel(
        input_channels=hp.input_channels,
        input_size=hp.input_size,
        base_model=hp.byol_base_model,
        widen=hp.byol_widen,
        out_dim=hp.byol_out_dim,
        hidden_size=hp.byol_hidden_size,
        initial_tau=hp.byol_initial_tau,
        crop_ratio=(hp.byol_crop_min, hp.byol_crop_max),
        timeout_ratio=(hp.byol_timeout_min, hp.byol_timeout_max),
        num_classes=num_classes,
    )


def add_byol_args(parser):
    g = parser.add_argument_group("BYOL")
    g.add_argument("--byol-base-model", dest="byol_base_model", type=str,
                   default="xresnet1d50", choices=["xresnet1d50", "xresnet1d101"])
    g.add_argument("--byol-widen", dest="byol_widen", type=float, default=1.0)
    g.add_argument("--byol-out-dim", dest="byol_out_dim", type=int, default=16)
    g.add_argument("--byol-hidden-size", dest="byol_hidden_size", type=int, default=512,
                   help="projector / predictor 的隐层维度")
    g.add_argument("--byol-initial-tau", dest="byol_initial_tau", type=float,
                   default=0.996, help="EMA momentum 初值")
    # ---- 官方优化器/调度（bolts_config.yaml）----
    g.add_argument("--byol-lr", dest="byol_lr", type=float, default=0.00229)
    g.add_argument("--byol-weight-decay", dest="byol_weight_decay", type=float,
                   default=1e-5, help="")
    g.add_argument("--byol-warmup-epochs", dest="byol_warmup_epochs", type=float,
                   default=10.0,
                   help="默认 10 epoch warmup")
    g.add_argument("--byol-ref-batch", dest="byol_ref_batch", type=float, default=8192.0,
                   help="batch_size")
    g.add_argument("--byol-lr-scale", dest="byol_lr_scale", type=float, default=1.0)
    g.add_argument("--byol-crop-min", dest="byol_crop_min", type=float, default=0.5)
    g.add_argument("--byol-crop-max", dest="byol_crop_max", type=float, default=1.0)
    g.add_argument("--byol-timeout-min", dest="byol_timeout_min", type=float, default=0.2)
    g.add_argument("--byol-timeout-max", dest="byol_timeout_max", type=float, default=0.4)
    # ---- 官方 eval.py 微调（xresnet1d）----
    g.add_argument("--byol-ft-lr", dest="byol_ft_lr", type=float, default=1e-2)
    g.add_argument("--byol-ft-wd", dest="byol_ft_wd", type=float, default=1e-1)
    g.add_argument("--byol-head-lr", dest="byol_head_lr", type=float, default=8e-3)
    g.add_argument("--byol-official-hparams", dest="byol_official_hparams",
                   type=int, default=1, choices=[1, 0],
                   help="官方参数配置")
    g.add_argument("--byol-early-stop", dest="byol_early_stop", type=int,
                   default=0, choices=[1, 0],
                   help="早停")
    g.add_argument("--byol-es-patience", dest="byol_es_patience", type=int, default=10)
    g.add_argument("--byol-grad-clip", dest="byol_grad_clip", type=float, default=0.0)
    return parser


def _copy_ns(ns):
    import argparse
    return argparse.Namespace(**vars(ns))