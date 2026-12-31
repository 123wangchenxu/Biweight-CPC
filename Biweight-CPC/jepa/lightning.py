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
from jepa.model import JEPAModel, describe_model
__all__ = ["base", "LightningJEPA", "add_jepa_args", "build_jepa_model",
           "JEPAModel", "describe_model"]


class LightningJEPA(base.LightningCPC):
    def __init__(self, hparams):
        hp = _copy_ns(hparams)
        if getattr(hp, "fusion", None) != "concat":
            print(f"[jepa] --fusion={hp.fusion} 对 JEPA 分支无意义，已按 concat 处理")
        hp.fusion = "concat"
        super().__init__(hp)
        try:
            base_nc = self.model_cpc.num_classes
        except Exception:
            base_nc = None
        n_cls = _resolve_num_classes(self.hparams, base_nc)
        self.model_cpc = build_jepa_model(self.hparams, num_classes=n_cls)
        self._contrast_two_stage = False
        self._contrast_stage = 0

        if self.hparams.finetune and (self.hparams.linear_eval
                                      or self.hparams.train_head_only):
            for p in self.model_cpc.parameters():
                p.requires_grad_(False)
            for p in self.model_cpc.head.parameters():
                p.requires_grad_(True)
            print("[jepa] 线性探针：只训练 head")

        print(f"[jepa] {describe_model(self.model_cpc)}")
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
                f"[jepa] 类别数不一致：数据里有 {n_real} 类（lbl_itos），")

    def _print_parity_snapshot(self):
        hp = self.hparams
        rem = int(hp.input_size) % int(hp.jepa_patch)
        if rem:
            print(f"[jepa][WARN] input_size={hp.input_size} 不是 jepa_patch="
                  f"{hp.jepa_patch} 的整数倍，尾部 {rem} 个采样点会被丢弃")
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
              f" normalize={hp.normalize}"
              f" disc_lr_factor={hp.discriminative_lr_factor}")

    def _total_steps(self):
        n = getattr(self, "train_dataset", None)
        acc = max(1, int(getattr(self.hparams, "accumulate", 1) or 1))
        if n is None:
            return max(1, self.hparams.epochs * 100)
        return max(1, (len(n) // self.hparams.batch_size // acc) * self.hparams.epochs)

    def _param_tiers(self):
        m, f = self.model_cpc, float(self.hparams.discriminative_lr_factor)
        if not hasattr(m, "encoder"):
            return [("all", list(m.parameters()), 1.0)]
        enc = m.encoder
        depth = len(enc.blocks)
        half = depth // 2
        tiers = []
        tiers.append(("shallow", list(enc.patch_embed.parameters()), f ** 2))
        tiers.append(("mid", [p for b in enc.blocks[:half] for p in b.parameters()], f))
        deep = [p for b in enc.blocks[half:] for p in b.parameters()]
        deep += list(enc.norm.parameters())
        if getattr(enc, "registers", None) is not None:
            deep += [enc.registers]
        tiers.append(("deep", deep, 1.0))
        if hasattr(m, "pool"):
            deep2 = list(m.pool.parameters())
            tiers.append(("pool", deep2, 1.0))
        tiers.append(("head", list(m.head.parameters()), 1.0))
        return tiers

    def configure_optimizers(self):
        hp = self.hparams
        m = self.model_cpc
        decay_ids = set()
        for _, module in m.named_modules():
            if isinstance(module, (nn.Linear, nn.Conv1d)):
                for pname, p in module.named_parameters(recurse=False):
                    if pname == "weight":
                        decay_ids.add(id(p))
        groups, seen = [], set()
        for name, params, scale in self._param_tiers():
            dec, nodec = [], []
            for p in params:
                if not p.requires_grad or id(p) in seen:
                    continue
                seen.add(id(p))
                (dec if id(p) in decay_ids else nodec).append(p)
            if dec:
                groups.append({"params": dec, "lr": self.lr * scale,
                               "weight_decay": hp.weight_decay, "name": name})
            if nodec:
                groups.append({"params": nodec, "lr": self.lr * scale,
                               "weight_decay": 0.0, "name": name + "_nodecay"})
        groups = [g for g in groups if g["params"]]
        if not groups:
            raise SystemExit("[jepa] 没有可训练参数")
        opt_eps = float(hp.jepa_ft_eps) if hp.finetune else float(hp.jepa_opt_eps)
        total = self._total_steps()
        if int(getattr(hp, "jepa_official_hparams", 1)) == 1:
            if hp.finetune:
                lr_start, lr_peak, lr_end = 1e-6, 1e-3, 1e-5
                warm_abs, wd_start, wd_end = 200, 1e-2, 1e-2
            else:
                lr_start, lr_peak, lr_end = 1e-6, 1e-3, 1e-6
                warm_abs, wd_start, wd_end = 10_000, 1e-2, 1e-1
            warm = max(1, min(warm_abs, total // 10))
            ref_batch = 128.0 if hp.finetune else 2048.0
            eff = float(hp.batch_size) * max(1, int(getattr(hp, "accumulate", 1) or 1))
            _s = (eff / ref_batch) ** 0.5 * float(getattr(hp, "jepa_lr_scale", 1.0))
            lr_start, lr_peak, lr_end = lr_start * _s, lr_peak * _s, lr_end * _s
            for g in groups:
                g["lr"] = lr_peak
                g["weight_decay"] = 0.0 if g["name"].endswith("_nodecay") else wd_start
            opt = torch.optim.AdamW(groups, lr=lr_peak, betas=(0.9, 0.99),
                                    eps=opt_eps, weight_decay=0.0)
            sched = OfficialSched(
                opt, warm=warm, total=total,
                lr_start=lr_start, lr_peak=lr_peak, lr_end=lr_end,
                wd_start=wd_start, wd_end=wd_end,
                no_decay_flags=[g["name"].endswith("_nodecay") for g in groups])
            print(f"[jepa] AdamW betas=(0.9,0.99) eps={opt_eps:g} ")
            print(f"[jepa]：lr {lr_start:g}→{lr_peak:g}→{lr_end:g}"
                  f"（×{_s:.4g}=sqrt({eff:g}/{ref_batch:.0f})×{float(getattr(hp, 'jepa_lr_scale', 1.0)):g}），"
                  f"warmup {warm} 步（{warm_abs}），"
                  f"wd {wd_start:g}→{wd_end:g}（cosine），总步数 {total}")
            return {"optimizer": opt,
                    "lr_scheduler": {"scheduler": sched, "interval": "step"}}

        opt = torch.optim.AdamW(groups, lr=self.lr,
                                betas=(0.9, hp.jepa_beta2),
                                eps=opt_eps,
                                weight_decay=0.0)
        print(f"[jepa] AdamW betas=(0.9,{hp.jepa_beta2}) eps={opt_eps:g}"
              f"（预训练 1e-6 / 微调 1e-8）")
        for g in groups:
            print(f"       {g['name']:<16} lr={g['lr']:.2e}  "
                  f"wd={g['weight_decay']:.1e}  "
                  f"params={sum(p.numel() for p in g['params']):,}")

        if hp.jepa_lr_schedule == "constant":
            print(f"[jepa] 学习率调度: 常数（与 CPC 臂同构，无 warmup / 无衰减）"
                  f" | 计划 {total} 步")
            return opt

        warm = max(1, int(total * hp.jepa_warmup_frac))
        floor = float(hp.jepa_lr_floor)

        def lr_lambda(step):
            if step < warm:
                return (step + 1) / warm
            prog = min(max((step - warm) / max(1, total - warm), 0.0), 1.0)
            return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * prog))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        print(f"[jepa] 学习率调度: warmup {warm} 步 -> cosine 到 lr×{floor:g}"
              f" | 计划 {total} 步")
        return {"optimizer": opt,
                "lr_scheduler": {"scheduler": sched, "interval": "step"}}
    def training_step(self, batch, batch_idx):
        return super().training_step(batch, batch_idx)

    def on_train_batch_end(self, outputs, batch, batch_idx, *args, **kwargs):
        m = self.model_cpc
        if not (isinstance(m, JEPAModel) and m.num_classes is None):
            return
        acc = max(1, int(getattr(self.hparams, "accumulate", 1) or 1))
        if (batch_idx + 1) % acc != 0:
            return
        m.update_ema(self.global_step, self._total_steps())
        try:
            self.log("ema_m", float(m._last.get("ema_m", 0.0)), prog_bar=False)
            self.log("mask_ratio", float(m._last.get("mask_ratio", 0.0)),
                     prog_bar=False)
            self.log("aux/n_ctx", float(m._last.get("n_ctx", 0.0)), prog_bar=False)
        except Exception:
            pass

    @staticmethod
    def _interp_pos(v, target):
        src = torch.as_tensor(v).float()
        if src.dim() != 3 or src.size(0) != 1 or src.size(1) == target.size(1):
            return None
        out = torch.nn.functional.interpolate(
            src.transpose(1, 2), size=int(target.size(1)), mode="linear",
            align_corners=False)
        return out.transpose(1, 2)

    def load_weights_from_checkpoint(self, checkpoint):
        ckpt = torch.load(checkpoint, map_location="cpu")
        sd = ckpt.get("state_dict", ckpt)
        cur = self.state_dict()
        new, skipped, interp = {}, 0, []
        for k, v in sd.items():
            if ".predictor." in k:
                skipped += 1
                continue
            nk = k.replace("model_cpc.target_encoder.", "model_cpc.encoder.")
            if ".context_encoder." in nk:
                skipped += 1
                continue
            if nk not in cur:
                skipped += 1
                continue
            if cur[nk].shape == v.shape:
                new[nk] = v
            elif nk.endswith(".pos") or nk.endswith(".pos_embed"):
                ad = self._interp_pos(v, cur[nk])
                if ad is not None:
                    new[nk] = ad.to(cur[nk].dtype)
                    interp.append(nk)
            else:
                skipped += 1
        cur.update(new)
        self.load_state_dict(cur)
        miss = [k for k in cur if k not in new and ".head." not in k]
        print(f"=> JEPA: 从 {checkpoint} 加载 {len(new)} 个张量，"
              f"跳过 {skipped} 个（predictor/context_encoder/形状不符）")
        for s in interp:
            print(f"   位置编码插值: {s}")
        if miss:
            print(f"[WARN] 有 {len(miss)} 个非 head 参数没加载上，例如 {miss[:5]}")
        bad_patch = [k for k in cur if "patch_embed" in k and k not in new]
        if bad_patch:
            raise SystemExit(
                " --jepa-patch 与预训练 ckpt 不一致；")

    def validation_epoch_end(self, outputs_all):
        if not self.hparams.finetune:
            return
        super().validation_epoch_end(outputs_all)

    def on_train_epoch_end(self, *args, **kwargs):
        if self.hparams.finetune:
            return
        m = self.model_cpc
        if not (isinstance(m, JEPAModel) and m.num_classes is None):
            return
        try:
            rep = m.get_aux_report()
            if rep:
                print("[jepa] epoch", self.current_epoch, " ",
                      "  ".join(f"{k}={v:.4f}" for k, v in rep.items()))
        except Exception as e:
            print(f"[jepa] 报告读取失败（忽略）：{e}")


# ==============================================================================
def _resolve_num_classes(hp, base_nc):
    if not hp.finetune:
        return None
    explicit = int(getattr(hp, "num_classes", 0) or 0)
    if explicit > 0:
        print(f"[jepa] num_classes={explicit}（来自 --num-classes）")
        return explicit
    if base_nc:
        print(f"[jepa] num_classes={base_nc}（沿用基类对 "
              f"--finetune-dataset={hp.finetune_dataset} 的映射）")
        return int(base_nc)
    raise SystemExit(
        f"[jepa] 基类里没有 --finetune-dataset={hp.finetune_dataset} 的类别数映射")


def build_jepa_model(hp, num_classes=None):
    if not hp.finetune:
        drop = float(hp.jepa_dropout)                 # 预训练 0.0
    elif hp.linear_eval or hp.train_head_only:
        drop = 0.0                                   # 对齐 linear.yaml
        print("[jepa] 线性探针：encoder dropout 用 0.0（对齐 linear.yaml）")
    else:
        drop = float(hp.jepa_ft_dropout)             # 默认 0.05，对齐 finetune.yaml
        print(f"[jepa] 微调 encoder dropout = {drop:g}（对齐 finetune.yaml 的 0.05；"
              f"两阶段配置是 0.1，需要时用 --jepa-ft-dropout 0.1）")
    return JEPAModel(
        input_channels=hp.input_channels,
        input_size=hp.input_size,
        patch=hp.jepa_patch,
        dim=hp.jepa_dim,
        depth=hp.jepa_depth,
        heads=hp.jepa_heads,
        predictor_dim=hp.jepa_predictor_dim,
        predictor_depth=hp.jepa_predictor_depth,
        predictor_heads=hp.jepa_predictor_heads,
        drop=drop,
        attn_drop=hp.jepa_attn_dropout,
        qkv_bias=hp.jepa_qkv_bias,
        bias=hp.jepa_bias,
        norm_eps=hp.jepa_norm_eps,
        layer_scale_eps=hp.jepa_layer_scale,
        num_classes=num_classes,
        head=hp.jepa_head,
        head_drop=hp.dropout_head,
        mask_ratio=(hp.jepa_mask_min, hp.jepa_mask_max),
        min_block_frac=hp.jepa_min_block,
        ema_start=hp.jepa_ema_start,
        ema_end=hp.jepa_ema_end,
        loss=hp.jepa_loss,
    )


def add_jepa_args(parser):
    g = parser.add_argument_group("JEPA")
    g.add_argument("--jepa-patch", type=int, default=5,
                   help="patch大小")
    g.add_argument("--jepa-dim", type=int, default=384)
    g.add_argument("--jepa-depth", type=int, default=8)
    g.add_argument("--jepa-heads", type=int, default=6)
    g.add_argument("--jepa-predictor-dim", type=int, default=192)
    g.add_argument("--jepa-predictor-depth", type=int, default=8)
    g.add_argument("--jepa-predictor-heads", type=int, default=6)
    g.add_argument("--jepa-dropout", type=float, default=0.0,
                   help="encoder 的 dropout")
    g.add_argument("--jepa-ft-dropout", dest="jepa_ft_dropout", type=float,
                   default=0.05,
                   help="微调阶段 encoder dropout")
    g.add_argument("--jepa-attn-dropout", dest="jepa_attn_dropout",
                   type=float, default=0.0)
    g.add_argument("--jepa-head", type=str, default="register",
                   choices=["register", "attn"])
    g.add_argument("--jepa-mask-min", type=float, default=0.75)
    g.add_argument("--jepa-mask-max", type=float, default=0.85)
    g.add_argument("--jepa-min-block", type=float, default=0.05)
    g.add_argument("--jepa-ema-start", type=float, default=0.998)
    g.add_argument("--jepa-ema-end", type=float, default=0.9995)
    g.add_argument("--jepa-lr-scale", dest="jepa_lr_scale", type=float, default=1.0,
                   help="官方 lr 的整体缩放系数")
    g.add_argument("--jepa-early-stop", dest="jepa_early_stop", type=int, default=0,
                   choices=[1, 0],
                   help="早停")
    g.add_argument("--jepa-es-patience-steps", dest="jepa_es_patience_steps", type=int,
                   default=2000, help="早停步数")
    g.add_argument("--jepa-official-hparams", dest="jepa_official_hparams", type=int,
                   default=1, choices=[1, 0],
                   help="官方配置")
    g.add_argument("--jepa-lr-schedule", dest="jepa_lr_schedule", type=str,
                   default="constant", choices=["constant", "cosine"],
                   help="统一结构")
    g.add_argument("--jepa-warmup-frac", type=float, default=0.1,
                   help="仅 --jepa-lr-schedule cosine 时生效")
    g.add_argument("--jepa-lr-floor", type=float, default=1e-3,
                   help="lr-floor")
    g.add_argument("--jepa-beta2", type=float, default=0.99,
                   help="beta2")
    g.add_argument("--jepa-opt-eps", dest="jepa_opt_eps", type=float, default=1e-6,
                   help="opt-eps")
    g.add_argument("--jepa-ft-eps", dest="jepa_ft_eps", type=float, default=1e-8,
                   help="ft-eps")
    g.add_argument("--jepa-loss", type=str, default="l1", choices=["l1", "smooth_l1"],
                   help="损失")
    g.add_argument("--jepa-layer-scale", dest="jepa_layer_scale", type=float,
                   default=0.0, help="层缩放")
    g.add_argument("--jepa-norm-eps", dest="jepa_norm_eps", type=float, default=1e-6)
    g.add_argument("--jepa-qkv-bias", dest="jepa_qkv_bias", action="store_true",
                   default=False)
    g.add_argument("--jepa-bias", dest="jepa_bias", action="store_true", default=False,
                   help="线性层偏置")
    g.add_argument("--jepa-grad-clip", dest="jepa_grad_clip", type=float, default=0.0,
                   help="梯度裁剪")
    return parser


def _copy_ns(ns):
    import argparse
    return argparse.Namespace(**vars(ns))