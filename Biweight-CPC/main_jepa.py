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

from es_callback import EarlyStopOnMetric, patience_in_checks
from jepa.lightning import LightningJEPA, add_jepa_args, base


def main():
    parser = base.add_default_args()
    parser = base.add_model_specific_args(parser)
    parser = add_jepa_args(parser)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--num-classes", dest="num_classes", type=int, default=0,
                        help="类别数")
    parser.add_argument("--jepa-precision", dest="jepa_precision", type=str,
                        default="auto", choices=["auto", "bf16", "32", "16"],
                        help="精度")
    hparams = parser.parse_args()

    pl.seed_everything(hparams.seed)
    hparams.executable = "jepa"
    _enable_tf32()

    if not os.path.exists(hparams.output_path):
        os.makedirs(hparams.output_path)

    model = LightningJEPA(hparams)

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
        print("[jepa] 预训练不中途存盘：训练结束后保存一份 "
              "jepa_pretrain_final.ckpt")

    callbacks = []
    if (getattr(hparams, "jepa_lr_schedule", "constant") != "constant"
            or int(getattr(hparams, "jepa_official_hparams", 1)) == 1):
        callbacks.append(LearningRateMonitor())

    if hparams.finetune and int(getattr(hparams, "jepa_early_stop", 0)) == 1:
        total = model._total_steps()
        spe = max(1, total // max(1, hparams.epochs))
        n = patience_in_checks(hparams.jepa_es_patience_steps, spe, 0)
        callbacks.append(EarlyStopOnMetric("macro_auc_agg0", mode="max", patience=n))
        print(f"[jepa] 早停：patience={hparams.jepa_es_patience_steps} 步 "
              f"≈ {n} 次 epoch 级验证（官方每 100 步验证一次，patience 2000 步）")


    want = getattr(hparams, "jepa_precision", "auto")
    if want != "auto":
        precision = want if want in ("bf16",) else int(want)
    elif int(hparams.precision) == 16:
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            precision = "bf16"
        else:
            precision = 32
            print("[jepa][WARN] 显卡不支持 bf16，而官方不使用 fp16 → 退回 fp32")
    else:
        precision = int(hparams.precision)
    print(f"[jepa] precision = {precision}"
          f"（官方只支持 bfloat16 / float32；基类传入的是 {hparams.precision}）")


    grad_clip_val = float(hparams.jepa_grad_clip) if hparams.jepa_grad_clip > 0 else 0.0
    print(f"[jepa] gradient_clip_val = {grad_clip_val}"
          f"{'（关闭）' if grad_clip_val == 0 else ''}")


    limit_val_batches = 1.0 if hparams.finetune else 0

    trainer_kwargs = dict(
        accumulate_grad_batches=hparams.accumulate,
        max_epochs=hparams.epochs,
        min_epochs=hparams.epochs,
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
        if precision == "bf16":
            print(f"[jepa][WARN] 当前 PL 不接受 precision='bf16'（{type(e).__name__}: {e}）"
                  f" → 退回 fp32")
            trainer = pl.Trainer(precision=32, **trainer_kwargs)
        else:
            raise

    trainer.fit(model)

    if not hparams.finetune:
        final_ckpt = os.path.join(logger.log_dir, "jepa_pretrain_final.ckpt")
        trainer.save_checkpoint(final_ckpt)
        print(f"[jepa] 预训练结束，权重已保存: {final_ckpt}")
        print(f"[jepa] 微调时用: --pretrained {final_ckpt}")


def _enable_tf32():
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        print("[jepa] TF32 已开启（与官方一致）")


if __name__ == "__main__":
    main()