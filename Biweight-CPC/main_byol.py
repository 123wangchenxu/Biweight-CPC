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
from byol.lightning import LightningBYOL, add_byol_args, base


def main():
    parser = base.add_default_args()
    parser = base.add_model_specific_args(parser)
    parser = add_byol_args(parser)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--num-classes", dest="num_classes", type=int, default=0,
                        help="类别数")
    hparams = parser.parse_args()

    pl.seed_everything(hparams.seed)
    hparams.executable = "byol"
    _enable_tf32()

    if not os.path.exists(hparams.output_path):
        os.makedirs(hparams.output_path)

    model = LightningBYOL(hparams)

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
        print("[byol] 预训练不中途存盘：训练结束后保存一份 byol_pretrain_final.ckpt")

    callbacks = []
    if not hparams.finetune and int(getattr(hparams, "byol_official_hparams", 1)) == 1:
        callbacks.append(LearningRateMonitor())

    if hparams.finetune and int(getattr(hparams, "byol_early_stop", 0)) == 1:
        callbacks.append(EarlyStopOnMetric("macro_auc_agg0", mode="max",
                                           patience=hparams.byol_es_patience))
        print(f"[byol] 早停：monitor=macro_auc_agg0 "
              f"patience={hparams.byol_es_patience} epoch")

    limit_val_batches = 1.0 if hparams.finetune else 0

    grad_clip_val = float(getattr(hparams, "byol_grad_clip", 0.0))
    trainer_kwargs = dict(
        accumulate_grad_batches=hparams.accumulate,
        max_epochs=hparams.epochs,
        min_epochs=1,
        limit_val_batches=limit_val_batches,
        gradient_clip_val=grad_clip_val if grad_clip_val > 0 else 0.0,
        default_root_dir=hparams.output_path,
        num_sanity_val_steps=0,
        logger=logger,
        checkpoint_callback=checkpoint_callback,
        callbacks=callbacks,
        benchmark=True,
        gpus=hparams.gpus,
        num_nodes=hparams.num_nodes,
        precision=int(hparams.precision),
        progress_bar_refresh_rate=0,
        weights_summary="top",
        resume_from_checkpoint=None if hparams.resume == "" else hparams.resume)

    trainer = pl.Trainer(**trainer_kwargs)
    trainer.fit(model)

    if not hparams.finetune:
        final_ckpt = os.path.join(logger.log_dir, "byol_pretrain_final.ckpt")
        trainer.save_checkpoint(final_ckpt)
        print(f"[byol] 预训练结束，权重已保存: {final_ckpt}")
        print(f"[byol] 微调时用: --pretrained {final_ckpt}")


def _enable_tf32():
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        print("[byol] TF32 已开启")


if __name__ == "__main__":
    main()