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
import os

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger

from es_callback import EarlyStopOnMetric
from mae.lightning import LightningMAE, add_mae_args, base


def main():
    parser = base.add_default_args()
    parser = base.add_model_specific_args(parser)
    parser = add_mae_args(parser)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--num-classes", dest="num_classes", type=int, default=0,
                        help="类别数")
    parser.add_argument("--mae-precision", dest="mae_precision", type=str,
                        default="auto", choices=["auto", "32", "bf16", "16"],
                        help="auto = 沿用论文设置")
    hparams = parser.parse_args()

    pl.seed_everything(hparams.seed)
    hparams.executable = "mae"
    _enable_tf32()

    if not os.path.exists(hparams.output_path):
        os.makedirs(hparams.output_path)

    model = LightningMAE(hparams)

    if hparams.pretrained != "":
        print("Loading pretrained weights from", hparams.pretrained)
        model.load_weights_from_checkpoint(hparams.pretrained)

    logger = TensorBoardLogger(save_dir=hparams.output_path, name="")
    print("Output directory:", logger.log_dir)

    if hparams.finetune:
        checkpoint_callback = ModelCheckpoint(
            dirpath=os.path.join(logger.log_dir, "best_model"),
            save_top_k=1,
            save_last=True,
            verbose=True,
            monitor="macro_auc_agg0",
            mode="max")
    else:
        checkpoint_callback = False
        print("[mae] 预训练不中途存盘：训练结束后保存一份 mae_pretrain_final.ckpt")

    callbacks = []
    if (getattr(hparams, "mae_lr_schedule", "constant") != "constant"
            or int(getattr(hparams, "mae_official_hparams", 1)) == 1):
        callbacks.append(LearningRateMonitor())

    if hparams.finetune and int(getattr(hparams, "mae_early_stop", 0)) == 1:
        mon = getattr(hparams, "mae_es_monitor", "val_loss")
        callbacks.append(EarlyStopOnMetric(mon,
                                           mode="min" if mon == "val_loss" else "max",
                                           patience=hparams.mae_es_patience))
        print(f"[mae] 早停：monitor={mon} patience={hparams.mae_es_patience} epoch"
              f"（忠实原文：loss 连续 3 epoch 不降则停）")

    want = getattr(hparams, "mae_precision", "auto")
    if want == "auto":
        precision = 32
        if int(hparams.precision) != 32:
            print(f"[mae] 基类传入 precision={hparams.precision}，"
                  f"但论文不使用 AMP -> 强制 fp32")
    else:
        precision = want if want in ("bf16",) else int(want)
    print(f"[mae] precision = {precision}（论文不使用 AMP / 梯度缩放）")

    grad_clip_val = float(hparams.mae_grad_clip) if hparams.mae_grad_clip > 0 else 0.0

    limit_val_batches = 1.0 if hparams.finetune else 0

    trainer_kwargs = dict(
        accumulate_grad_batches=hparams.accumulate,
        max_epochs=hparams.epochs,
        min_epochs=1,
        limit_val_batches=limit_val_batches,
        gradient_clip_val=grad_clip_val,
        default_root_dir=hparams.output_path,
        num_sanity_val_steps=0,
        logger=logger,
        checkpoint_callback=checkpoint_callback,
        callbacks=callbacks,
        benchmark=True,
        gpus=hparams.gpus,
        num_nodes=hparams.num_nodes,
        progress_bar_refresh_rate=0,
        weights_summary="top",
        resume_from_checkpoint=None if hparams.resume == "" else hparams.resume)

    try:
        trainer = pl.Trainer(precision=precision, **trainer_kwargs)
    except Exception as e:
        if precision != 32:
            print(f"[mae][WARN] PL 不接受 precision={precision!r}（{type(e).__name__}: {e}）"
                  f" -> 退回 fp32")
            trainer = pl.Trainer(precision=32, **trainer_kwargs)
        else:
            raise

    trainer.fit(model)

    if not hparams.finetune:
        final_ckpt = os.path.join(logger.log_dir, "mae_pretrain_final.ckpt")
        trainer.save_checkpoint(final_ckpt)
        print(f"[mae] 预训练结束，权重已保存: {final_ckpt}")
        print(f"[mae] 微调时用: --pretrained {final_ckpt}")


def _enable_tf32():
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        print("[mae] TF32 已开启")


if __name__ == "__main__":
    main()