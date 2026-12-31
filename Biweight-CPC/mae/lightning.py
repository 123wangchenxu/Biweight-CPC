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
from mae.model import MAEModel, describe_model

__all__ = ["base", "LightningMAE", "add_mae_args", "build_mae_model"]


class LightningMAE(base.LightningCPC):
    def __init__(self, hparams):
        hp = _copy_ns(hparams)
        hp.fusion = "concat"

        super().__init__(hp)          
        try:
            base_nc = self.model_cpc.num_classes
        except Exception:
            base_nc = None
        n_cls = _resolve_num_classes(self.hparams, base_nc)
        self.model_cpc = build_mae_model(self.hparams, num_classes=n_cls)
        self._contrast_two_stage = False
        self._contrast_stage = 0

        if self.hparams.finetune and (self.hparams.linear_eval
                                      or self.hparams.train_head_only):
            for p in self.model_cpc.parameters():
                p.requires_grad_(False)
            for p in self.model_cpc.head.parameters():
                p.requires_grad_(True)
            print("[mae] 线性探针：只训练 head")

        print(f"[mae] {describe_model(self.model_cpc)}")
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
                f"[mae] 类别数不一致：数据里有 {n_real} 类（lbl_itos）")

    def _print_parity_snapshot(self):
        hp = self.hparams
        if int(hp.input_size) % int(hp.mae_patch_time):
            raise SystemExit(
                f"[mae] input_size={hp.input_size} 必须能被 mae_patch_time="
                f"{hp.mae_patch_time} 整除")
        gh = int(hp.input_channels)
        gw = int(hp.input_size) // int(hp.mae_patch_time)
        print(f"[mae] grid = {gh} lead × {gw} 时间片 = {gh * gw} token "
              f"（每 token = {hp.mae_patch_time} 点）")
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

    def _total_steps(self):
        n = getattr(self, "train_dataset", None)
        acc = max(1, int(getattr(self.hparams, "accumulate", 1) or 1))
        if n is None:
            return max(1, self.hparams.epochs * 100)
        return max(1, (len(n) // self.hparams.batch_size // acc) * self.hparams.epochs)

    def configure_optimizers(self):
        hp, m = self.hparams, self.model_cpc
        decay, no_decay = [], []
        for name, p in m.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim <= 1 or name.endswith(".bias"):
                no_decay.append(p)
            else:
                decay.append(p)
        groups = []
        if no_decay:
            groups.append({"params": no_decay, "weight_decay": 0.0, "no_decay": True})
        if decay:
            groups.append({"params": decay, "weight_decay": hp.weight_decay,
                           "no_decay": False})
        if not groups:
            raise SystemExit("[mae] 没有可训练参数")

        total = self._total_steps()
        if int(getattr(hp, "mae_official_hparams", 1)) == 1:
            if hp.finetune:
                opt = torch.optim.Adam([{"params": no_decay + decay, "weight_decay": 0.0}],
                                       lr=1e-4, betas=(0.9, 0.999), eps=1e-8)
                print("[mae] ：Adam lr=1e-4, betas=(0.9,0.999), "
                      "wd=0, 常数")
                return opt
            warm = max(1, int(total * hp.mae_warmup_frac))
            _s = float(getattr(hp, "mae_lr_scale", 1.0))
            mae_wd = float(getattr(hp, "mae_wd", 0.05))
            for g in groups:
                g["weight_decay"] = 0.0 if g.get("no_decay", False) else mae_wd
            opt = torch.optim.AdamW(groups, lr=1.5e-4 * _s, betas=(0.9, 0.95),
                                    eps=1e-8, weight_decay=0.0)
            sched = OfficialSched(opt, warm=warm, total=total,
                                  lr_start=0.0, lr_peak=1.5e-4 * _s, lr_end=0.0,
                                  wd_start=mae_wd, wd_end=mae_wd,
                                  no_decay_flags=[g["no_decay"] for g in groups])
            print(f"[mae] AdamW lr={1.5e-4 * _s:.3g} "
                  f"(=1.5e-4×{_s:g}) betas=(0.9,0.95) "
                  f"eps=1e-8 wd={mae_wd:g}，"
                  f"warmup {warm} 步 → cosine 到 0，总步数 {total}")
            return {"optimizer": opt,
                    "lr_scheduler": {"scheduler": sched, "interval": "step"}}
        opt = torch.optim.AdamW(groups, lr=self.lr,
                                betas=(0.9, hp.mae_beta2),
                                eps=hp.mae_opt_eps,
                                weight_decay=0.0)
        nd = sum(p.numel() for p in no_decay)
        dc = sum(p.numel() for p in decay)
        print(f"[mae] AdamW lr={self.lr:g} betas=(0.9,{hp.mae_beta2}) "
              f"eps={hp.mae_opt_eps:g} wd={hp.weight_decay:g} | "
              f"衰减 {dc:,} / 不衰减 {nd:,}")

        if hp.mae_lr_schedule == "constant":
            print(f"[mae] 学习率调度: 常数（与 CPC/JEPA 臂同构）| 计划 {total} 步")
            return opt
        warm = max(1, int(total * hp.mae_warmup_frac))
        floor = float(hp.mae_lr_floor)

        def lr_lambda(step):
            if step < warm:
                return (step + 1) / warm
            prog = min(max((step - warm) / max(1, total - warm), 0.0), 1.0)
            return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * prog))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        print(f"[mae] 学习率调度: warmup {warm} 步 → cosine 到 lr×{floor:g}")
        return {"optimizer": opt,
                "lr_scheduler": {"scheduler": sched, "interval": "step"}}

    def training_step(self, batch, batch_idx):
        return super().training_step(batch, batch_idx)

    @staticmethod
    def _interp_pos(v, target, leads):
        v = torch.as_tensor(v).float()
        if v.shape == target.shape:
            return v
        n0, n1 = v.shape[1], target.shape[1]
        if n0 % leads != 0 and (n0 - 1) % leads == 0:
            v = v[:, 1:]                       # 丢掉 cls 位
            n0 = v.shape[1]
        d = v.shape[-1]
        gw0 = n0 // leads
        gw1 = n1 // leads
        if n0 != leads * gw0 or n1 != leads * gw1:
            raise RuntimeError(
                f"pos_embed 无法重排: ckpt {tuple(v.shape)} -> target {tuple(target.shape)} "
                f"(leads={leads})")
        p = v.reshape(1, leads, gw0, d).permute(0, 3, 1, 2)
        p = torch.nn.functional.interpolate(p, size=(leads, gw1), mode="bilinear",
                                            align_corners=False)
        return p.permute(0, 2, 3, 1).reshape(1, leads * gw1, d)

    def load_weights_from_checkpoint(self, checkpoint):
        ckpt = torch.load(checkpoint, map_location="cpu")
        sd = ckpt.get("state_dict", ckpt)
        cur = self.state_dict()
        leads = int(self.hparams.input_channels)
        new, skipped, interp = {}, 0, []
        for k, v in sd.items():
            if ("decoder_embed" in k or "decoder_blocks" in k
                    or "decoder_norm" in k or "decoder_pred" in k
                    or "decoder_pos_embed" in k or "mask_token" in k):
                skipped += 1
                continue
            if k not in cur:
                skipped += 1
                continue
            if cur[k].shape == v.shape:
                new[k] = v
            elif k.endswith("pos_embed"):
                new[k] = self._interp_pos(v, cur[k], leads).to(cur[k].dtype)
                interp.append(f"{k} {tuple(v.shape)} -> {tuple(cur[k].shape)}")
            else:
                skipped += 1
        cur.update(new)
        self.load_state_dict(cur)
        miss = [k for k in cur if k not in new and ".head." not in k]
        print(f"=> MAE: 从 {checkpoint} 加载 {len(new)} 个张量，跳过 {skipped} 个（解码器/形状不符）")
        for s in interp:
            print(f"   位置编码插值: {s}")
        if miss:
            print(f"[WARN] 有 {len(miss)} 个非 head 参数没加载上")
        bad_patch = [k for k in cur if "patch_embed" in k and k not in new]
        if bad_patch:
            raise SystemExit(
                "需确认 --mae-patch-time 与预训练 ckpt 一致；")
    def validation_epoch_end(self, outputs_all):
        if not self.hparams.finetune:
            return
        super().validation_epoch_end(outputs_all)

    def on_train_epoch_end(self, *args, **kwargs):
        if self.hparams.finetune:
            return
        m = self.model_cpc
        if not (isinstance(m, MAEModel) and m.num_classes is None):
            return
        try:
            rep = m.get_aux_report()
            if rep:
                print("[mae] epoch", self.current_epoch, " ",
                      "  ".join(f"{k}={v:.4f}" for k, v in rep.items()))
        except Exception as e:
            print(f"[mae] 报告读取失败（忽略）：{e}")


# ==============================================================================
def _resolve_num_classes(hp, base_nc):
    if not hp.finetune:
        return None
    explicit = int(getattr(hp, "num_classes", 0) or 0)
    if explicit > 0:
        print(f"[mae] num_classes={explicit}（来自 --num-classes）")
        return explicit
    if base_nc:
        print(f"[mae] num_classes={base_nc}（沿用基类对 "
              f"--finetune-dataset={hp.finetune_dataset} 的映射）")
        return int(base_nc)
    raise SystemExit(
        f"[mae] 基类里没有 --finetune-dataset={hp.finetune_dataset} 的类别数映射")


def build_mae_model(hp, num_classes=None):
    return MAEModel(
        input_channels=hp.input_channels,
        input_size=hp.input_size,
        patch_t=hp.mae_patch_time,
        dim=hp.mae_dim,
        depth=hp.mae_depth,
        heads=hp.mae_heads,
        decoder_dim=hp.mae_decoder_dim,
        decoder_depth=hp.mae_decoder_depth,
        decoder_heads=hp.mae_decoder_heads,
        mask_ratio=hp.mae_mask_ratio,
        norm_pix_loss=not hp.mae_no_norm_pix,
        drop=hp.mae_dropout,
        attn_drop=hp.mae_attn_dropout,
        init_values=hp.mae_init_values,
        norm_eps=hp.mae_norm_eps,
        num_classes=num_classes,
        use_cls_token=bool(int(getattr(hp, "mae_cls_token", 1))),
    )


def add_mae_args(parser):
    g = parser.add_argument_group("MAE")
    g.add_argument("--mae-patch-time", dest="mae_patch_time", type=int, default=50,
                   help="时间轴 patch 长度（点）")
    g.add_argument("--mae-dim", type=int, default=768, help="ViT-Base=768, Large=1024")
    g.add_argument("--mae-depth", type=int, default=12)
    g.add_argument("--mae-heads", type=int, default=12)
    g.add_argument("--mae-decoder-dim", dest="mae_decoder_dim", type=int, default=512)
    g.add_argument("--mae-decoder-depth", dest="mae_decoder_depth", type=int, default=8)
    g.add_argument("--mae-decoder-heads", dest="mae_decoder_heads", type=int, default=16)
    g.add_argument("--mae-mask-ratio", dest="mae_mask_ratio", type=float, default=0.75)
    g.add_argument("--mae-no-norm-pix", dest="mae_no_norm_pix", action="store_true",
                   default=False, help="关闭 per-patch 归一化")
    g.add_argument("--mae-dropout", type=float, default=0.0)
    g.add_argument("--mae-attn-dropout", dest="mae_attn_dropout", type=float, default=0.0)
    g.add_argument("--mae-init-values", dest="mae_init_values", type=float, default=0.0,
                   help="LayerScale 初值")
    g.add_argument("--mae-norm-eps", dest="mae_norm_eps", type=float, default=1e-6)
    g.add_argument("--mae-wd", dest="mae_wd", type=float, default=0.05,
                   help="官方模式预训练的 AdamW weight decay")
    g.add_argument("--mae-beta2", type=float, default=0.95)
    g.add_argument("--mae-opt-eps", dest="mae_opt_eps", type=float, default=1e-8)
    g.add_argument("--mae-lr-scale", dest="mae_lr_scale", type=float, default=1.0,
                   help="官方 lr 的整体缩放系数")
    g.add_argument("--mae-early-stop", dest="mae_early_stop", type=int, default=0,
                   choices=[1, 0],
                   help="早停")
    g.add_argument("--mae-es-patience", dest="mae_es_patience", type=int, default=3)
    g.add_argument("--mae-es-monitor", dest="mae_es_monitor", type=str,
                   default="val_loss", choices=["val_loss", "macro_auc_agg0"],
                   help="早停指标")
    g.add_argument("--mae-cls-token", dest="mae_cls_token", type=int, default=1,
                   choices=[1, 0],
                   help="预训练是否带 cls_token")
    g.add_argument("--mae-official-hparams", dest="mae_official_hparams", type=int,
                   default=1, choices=[1, 0],
                   help="超参数配置")
    g.add_argument("--mae-lr-schedule", dest="mae_lr_schedule", type=str,
                   default="constant", choices=["constant", "cosine"],
                   help="与 CPC/JEPA 臂同构")
    g.add_argument("--mae-warmup-frac", dest="mae_warmup_frac", type=float, default=0.05)
    g.add_argument("--mae-lr-floor", dest="mae_lr_floor", type=float, default=0.0)
    # ---- 论文：不用 AMP、用梯度裁剪 ----
    g.add_argument("--mae-grad-clip", dest="mae_grad_clip", type=float, default=1.0,
                   help="梯度裁剪")
    return parser


def _copy_ns(ns):
    import argparse
    return argparse.Namespace(**vars(ns))