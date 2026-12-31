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
from simclr.model import SimCLRModel, describe_model

__all__ = ["base", "LightningSimCLR", "add_simclr_args", "build_simclr_model"]


class LightningSimCLR(base.LightningCPC):
    def __init__(self, hparams):
        hp = _copy_ns(hparams)
        hp.fusion = "concat"
        super().__init__(hp)
        try:
            base_nc = self.model_cpc.num_classes
        except Exception:
            base_nc = None
        n_cls = _resolve_num_classes(self.hparams, base_nc)
        self.model_cpc = build_simclr_model(self.hparams, num_classes=n_cls)
        self._contrast_two_stage = False
        self._contrast_stage = 0

        if self.hparams.finetune and (self.hparams.linear_eval
                                      or self.hparams.train_head_only):
            for p in self.model_cpc.parameters():
                p.requires_grad_(False)
            for p in self.model_cpc.head.parameters():
                p.requires_grad_(True)
            print("[simclr] 线性探针：只训练 head")

        print(f"[simclr] {describe_model(self.model_cpc)}")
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
                f"[simclr] 类别数不一致：数据里有 {n_real} 类（lbl_itos）")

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

        if int(getattr(hp, "simclr_official_hparams", 1)) != 1:
            trainable = [p for p in m.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(trainable, lr=self.lr,
                                    weight_decay=hp.weight_decay)
            print(f"[simclr] 统一超参模式：AdamW lr={self.lr:g} "
                  f"wd={hp.weight_decay:g} 常数 lr")
            return opt
        wd = float(getattr(hp, "simclr_weight_decay", 1e-5))
        decay, nodecay = [], []
        for name, p in m.named_parameters():
            if not p.requires_grad:
                continue
            if any(key in name for key in ("bias", "bn")):
                nodecay.append(p)
            else:
                decay.append(p)
        groups, flags = [], []
        if decay:
            groups.append({"params": decay, "weight_decay": wd})
            flags.append(False)
        if nodecay:
            groups.append({"params": nodecay, "weight_decay": 0.0})
            flags.append(True)
        if not groups:
            raise SystemExit("[simclr] 没有可训练参数")

        eff = float(hp.batch_size) * max(1, int(getattr(hp, "accumulate", 1) or 1))
        ref = float(getattr(hp, "simclr_ref_batch", 8192))
        lr_scale = float(getattr(hp, "simclr_lr_scale", 1.0))
        if ref > 0:
            scale = (eff / ref) ** 0.5 * lr_scale
            scale_note = f"sqrt({eff:g}/{ref:g}) × {lr_scale:g}"
        else:
            scale = lr_scale
            scale_note = f"不缩放 × {lr_scale:g}"
        lr = float(getattr(hp, "simclr_lr", 0.00229)) * scale

        opt = torch.optim.Adam(groups, lr=lr)
        total = self._total_steps()
        spe = self._steps_per_epoch()
        warm_epochs = float(getattr(hp, "simclr_warmup_epochs", 10))
        warm = max(1, min(int(round(warm_epochs * spe)), max(1, total - 1)))
        sched = OfficialSched(
            opt, warm=warm, total=total,
            lr_start=0.0, lr_peak=lr, lr_end=0.0,
            wd_start=wd, wd_end=wd, no_decay_flags=flags)
        print(f"[simclr] ：Adam lr={lr:g}"
              f"（{getattr(hp, 'simclr_lr', 0.00229):g} × {scale_note}）"
              f", wd={wd:g}, temp={getattr(hp, 'simclr_temperature', 0.5):g}")
        print(f"[simclr] warmup {warm_epochs:g} epoch = {warm} 步 → cosine 到 0，"
              f"总步数 {total}；out_dim={getattr(hp, 'simclr_out_dim', 16)}，"
              f"增强 RandomResizedCrop+TimeOut")
        return {"optimizer": opt,
                "lr_scheduler": {"scheduler": sched, "interval": "step"}}

    def _configure_finetune_optimizer(self, hp, m):
        if int(getattr(hp, "simclr_official_hparams", 1)) != 1:
            trainable = [p for p in m.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(trainable, lr=self.lr,
                                    weight_decay=hp.weight_decay)
            print(f"[simclr] 微调：AdamW lr={self.lr:g} "
                  f"wd={hp.weight_decay:g} 常数 lr")
            return opt

        wd = float(getattr(hp, "simclr_ft_wd", 1e-1))
        if hp.linear_eval or hp.train_head_only:
            params = [p for p in m.head.parameters() if p.requires_grad]
            lr = float(getattr(hp, "simclr_head_lr", 8e-3)) * (float(hp.batch_size) / 256.0)
            print(f"[simclr] 微调(head-only/linear)：AdamW "
                  f"lr={lr:g} = 8e-3 × {hp.batch_size}/256, wd={wd:g}")
        else:
            params = [p for p in m.parameters() if p.requires_grad]
            lr = float(getattr(hp, "simclr_ft_lr", 1e-2))
            print(f"[simclr] 微调(full)：AdamW lr={lr:g}, wd={wd:g}，"
                  f"常数 lr")
        return torch.optim.AdamW(params, lr=lr, weight_decay=wd)

    def load_weights_from_checkpoint(self, checkpoint):
        ckpt = torch.load(checkpoint, map_location="cpu")
        sd = ckpt.get("state_dict", ckpt)
        cur = self.state_dict()
        new, skipped = {}, 0
        for k, v in sd.items():
            if k not in cur:
                skipped += 1
                continue
            if cur[k].shape == v.shape:
                new[k] = v
            else:
                skipped += 1
        cur.update(new)
        self.load_state_dict(cur)
        miss = [k for k in cur if k not in new and ".head." not in k]
        print(f"=> SimCLR: 从 {checkpoint} 加载 {len(new)} 个张量，"
              f"跳过 {skipped} 个（projection/head/形状不符）")
        if miss:
            print(f"[WARN] 有 {len(miss)} 个非 head 参数没加载上，例如 {miss[:5]}")

    def validation_epoch_end(self, outputs_all):
        if not self.hparams.finetune:
            return
        super().validation_epoch_end(outputs_all)

    def on_train_epoch_end(self, *args, **kwargs):
        if self.hparams.finetune:
            return
        m = self.model_cpc
        if not (isinstance(m, SimCLRModel) and m.num_classes is None):
            return
        try:
            rep = m.get_aux_report()
            if rep:
                print("[simclr] epoch", self.current_epoch, " ",
                      "  ".join(f"{k}={v:.4f}" for k, v in rep.items()))
        except Exception as e:
            print(f"[simclr] 报告读取失败（忽略）：{e}")


# ==============================================================================
def _resolve_num_classes(hp, base_nc):
    if not hp.finetune:
        return None
    explicit = int(getattr(hp, "num_classes", 0) or 0)
    if explicit > 0:
        print(f"[simclr] num_classes={explicit}（来自 --num-classes）")
        return explicit
    if base_nc:
        print(f"[simclr] num_classes={base_nc}（沿用基类对 "
              f"--finetune-dataset={hp.finetune_dataset} 的映射）")
        return int(base_nc)
    raise SystemExit(
        f"[simclr] 基类里没有 --finetune-dataset={hp.finetune_dataset} 的类别数映射")


def build_simclr_model(hp, num_classes=None):
    return SimCLRModel(
        input_channels=hp.input_channels,
        input_size=hp.input_size,
        base_model=hp.simclr_base_model,
        widen=hp.simclr_widen,
        out_dim=hp.simclr_out_dim,
        proj_hidden=hp.simclr_proj_hidden,
        temperature=hp.simclr_temperature,
        crop_ratio=(hp.simclr_crop_min, hp.simclr_crop_max),
        timeout_ratio=(hp.simclr_timeout_min, hp.simclr_timeout_max),
        num_classes=num_classes,
    )


def add_simclr_args(parser):
    g = parser.add_argument_group("SimCLR")
    g.add_argument("--simclr-base-model", dest="simclr_base_model", type=str,
                   default="xresnet1d50", choices=["xresnet1d50", "xresnet1d101"])
    g.add_argument("--simclr-widen", dest="simclr_widen", type=float, default=1.0)
    g.add_argument("--simclr-out-dim", dest="simclr_out_dim", type=int, default=16,
                   help="Projection 输出维度")
    g.add_argument("--simclr-proj-hidden", dest="simclr_proj_hidden", type=int,
                   default=512, help="Projection 隐层维度")
    g.add_argument("--simclr-temperature", dest="simclr_temperature", type=float,
                   default=0.5, help="NT-Xent 温度")
    g.add_argument("--simclr-lr", dest="simclr_lr", type=float, default=0.00229,
                   help="学习率")
    g.add_argument("--simclr-weight-decay", dest="simclr_weight_decay", type=float,
                   default=1e-5,
                   help="权重衰减")
    g.add_argument("--simclr-warmup-epochs", dest="simclr_warmup_epochs", type=float,
                   default=10.0,
                   help="warmup")
    g.add_argument("--simclr-ref-batch", dest="simclr_ref_batch", type=float,
                   default=8192.0,
                   help="batch")
    g.add_argument("--simclr-lr-scale", dest="simclr_lr_scale", type=float,
                   default=1.0, help="lr-scale")
    g.add_argument("--simclr-crop-min", dest="simclr_crop_min", type=float, default=0.5)
    g.add_argument("--simclr-crop-max", dest="simclr_crop_max", type=float, default=1.0)
    g.add_argument("--simclr-timeout-min", dest="simclr_timeout_min", type=float, default=0.2)
    g.add_argument("--simclr-timeout-max", dest="simclr_timeout_max", type=float, default=0.4)
    g.add_argument("--simclr-ft-lr", dest="simclr_ft_lr", type=float, default=1e-2)
    g.add_argument("--simclr-ft-wd", dest="simclr_ft_wd", type=float, default=1e-1)
    g.add_argument("--simclr-head-lr", dest="simclr_head_lr", type=float, default=8e-3,
                   help="head-only lr")
    g.add_argument("--simclr-official-hparams", dest="simclr_official_hparams",
                   type=int, default=1, choices=[1, 0],
                   help="超参数配置")
    g.add_argument("--simclr-early-stop", dest="simclr_early_stop", type=int,
                   default=0, choices=[1, 0],
                   help="早停")
    g.add_argument("--simclr-es-patience", dest="simclr_es_patience", type=int,
                   default=10, help="早停指标")
    g.add_argument("--simclr-grad-clip", dest="simclr_grad_clip", type=float,
                   default=0.0, help="梯度裁剪")
    return parser


def _copy_ns(ns):
    import argparse
    return argparse.Namespace(**vars(ns))