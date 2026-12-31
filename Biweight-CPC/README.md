# An ECG Classification Method Based on Bidirectional Weighted Contrastive Predictive Coding

A modified version of
[ecg-selfsupervised](https://github.com/tmehari/ecg-selfsupervised)
by Temesgen Mehari and contributors, licensed under GPL-3.0-only.

**Fork maintained by:** Wang Chenxu
**Modifications:** 2026

## Overview

Self-supervised representation learning for 12-lead ECG aims to learn useful representations from unlabeled recordings. This repository is a modified version of [ecg-selfsupervised](https://github.com/tmehari/ecg-selfsupervised), which applies contrastive predictive coding (CPC) to this task.This work proposes a Bidirectional Weighted Contrastive Predictive Coding (Bi-Weighted CPC) model. This model proposes a distance–similarity metric to measure the similarity of negative samples, designs a bidirectional long short-term memory network to enrich historical information, and, according to the characteristics of bidirectional historical information, proposes a feature fusion strategy in downstream tasks, thereby extracting time-step features in each direction while accounting for the role of its own time step.

## Changes from upstream

### Added

- main_mae.py
- main_jepa.py
- main_simclr.py
- main_byol.py
- main_cpc_lightning_final.py
- lr_scheduler.py
- lars_scheduling.py
- hv_sched.py
- es_callback.py
- pl_bolts_evaluator.py
- ssl_aug.py
- ssl_backbone.py
- simclr/lightning.py
- simclr/model.py
- jepa/lightning.py
- jepa/model.py
- byol/lightning.py
- byol/model.py
- mae/lightning.py
- mae/model.py
- clinical_ts/timeseries_utils_standard.py
- clinical_ts/cpc_final.py
- Credits.md

### Modified

- clinical_ts/xresnet1d.py
- clinical_ts/timeseries_utils.py
- clinical_ts/ecg_utils.py
- Readme.md
- models/xresnet1d.py
- models/basic_conv1d.py
- online_evaluator.py

### Removed

- clinical_ts/cpc.py
- custom_byol_bolts.py
- custom_simclr_bolts.py
- custom_moco_bolts.py
- custom_swav_bolts.py
- main_cpc_lightning.py

This fork maintains the `.py` files directly. The upstream nbdev
notebooks are not used or included.

## Data Source

### Pretrain

In the pre-training stage of this experiment, a private dataset was uniformly adopted. This dataset covers 67,727 unlabeled standard 12-lead electrocardiogram (ECG) records, with a sampling frequency of 500 Hz.

### Finetune

The PTB-XL dataset is a publicly available large-scale ECG dataset containing 21,837 12-lead ECG records from 18,885 patients, with a sampling frequency of 100 Hz [1].

The CPSC 2018 dataset [2] consists of 6,877 12-lead ECG records from 11 hospitals, with recording durations ranging from 6 s to 60 s and a sampling rate of 500 Hz. This dataset contains one normal type and eight abnormal types: AF, I-AVB, LBBB, RBBB, PAC, PVC, STD, and STE.

The Georgia 12-lead ECG Challenge (G12EC) dataset contains 10,344 12-lead ECG samples, each with a duration of 10 s and a sampling frequency of 500 Hz [3].

The original dataset is stored in the `dataset` directory.

## Data Preprocessing

Create `datapreprocessing.ipynb` in the `Biweight-CPC` directory and run the following script.

### Pretrain

1.Convert the raw data into .npy format.

import re
import numpy as np
from pathlib import Path

folder = Path(r"../Biweight-CPC/dataset/pretrain_data")
n_rows, n_cols = 12, 5000
dtype = np.float32

files = []
for p in folder.iterdir():
m = re.fullmatch(r"D6_(\d+)\.txt", p.name)
if m:
files.append((int(m.group(1)), p))
files.sort()
n_files = len(files)

data = np.empty((n_files, n_rows, n_cols), dtype=dtype)

for i, (_, p) in enumerate(files):
rows = []
with p.open("rb") as f:
for line in f:
s = line.strip()
if not s:
continue
if any(b > 127 for b in s):
break
vals = np.fromstring(s.decode("ascii"), sep=" ", dtype=dtype)
rows.append(vals)
if len(rows) == n_rows:
break
data[i] = np.vstack(rows)

out_dir = Path("data")
out_dir.mkdir(parents=True, exist_ok=True)
np.save(out_dir / "origin_data.npy", data)

print("shape:", data.shape, "dtype:", data.dtype)


2.download the data

from clinical_ts.timeseries_utils import *
from clinical_ts.ecg_utils import *
from pathlib import Path

target_fs = 100
target_root = Path("./ecg_data_processed")

data_root = Path("../Biweight-CPC/data/")
raw_data_path = data_root / "origin_data.npy"

target_fs = 100
target_folder_custom = Path("../Biweight-CPC/ecg_data_processed/") / f"origin_data{target_fs}"

df_custom, lbl_itos_custom, mean_custom, std_custom = prepare_custom_pretrain_data(
raw_npy_path=raw_data_path,
target_fs=target_fs,
fs=500,
channels=12,
channel_stoi=channel_stoi_default,
target_folder=target_folder_custom,
recreate_data=True,
)

reformat_as_memmap(
df_custom,
target_folder_custom / "memmap.npy",
data_folder=target_folder_custom,
delete_npys=True,
)

### Finetune

(1)download the dataset(CPSC,G12EC,ptb-xl)

Store the dataset in the `dataset` directory.

pass

(2)Convert the raw data into .npy format(signal,label)(Using CPSC as an example)

import os
import glob
import json
import numpy as np
import scipy.io as sio

DATA_DIR    = "../Biweight-CPC/dataset/CPSC"
OUTPUT_DIR  = "../Biweight-CPC/data/CPSC2018_processed"

FS, TARGET_SEC, N_LEADS = 500, 10, 12
TARGET_LEN = FS * TARGET_SEC          # 5000
TARGET_CLASSES = ['NORM', 'AF', 'I-AVB', 'LBBB', 'RBBB', 'PVC', 'PAC', 'STD', 'STE']

CPSC9_CODES = {
'426783006': 'NORM',
'164889003': 'AF',
'270492004': 'I-AVB',
'164909002': 'LBBB',
'429622005': 'RBBB',
'284470004': 'PVC',
'164884008': 'PAC',
'59118001':  'STD',
'164931005': 'STE',
}

os.makedirs(OUTPUT_DIR, exist_ok=True)
print(f"{os.path.abspath(OUTPUT_DIR)}")

def fix_length(sig, target_len=TARGET_LEN):
n = sig.shape[1]
if n >= target_len:
return sig[:, :target_len]
pad = np.zeros((sig.shape[0], target_len - n), dtype=sig.dtype)
return np.concatenate([sig, pad], axis=1)

mat_files = sorted(glob.glob(os.path.join(DATA_DIR, "**", "*.mat"), recursive=True))
print(f"find  {len(mat_files)} 个 .mat")

all_X, all_Y, no_label = [], [], []

for idx, mat_path in enumerate(mat_files):
rec_name = os.path.splitext(mat_path)[0]
base = os.path.basename(rec_name)
mat = sio.loadmat(mat_path)
key = next((k for k in ['val', 'p_signal'] if k in mat), None)
if key is None:
for k, v in mat.items():
if isinstance(v, np.ndarray) and v.ndim == 2 and N_LEADS in v.shape:
key = k
break

sig = mat[key].astype(np.float32)
if sig.shape[0] != N_LEADS and sig.shape[1] == N_LEADS:
sig = sig.T

all_X.append(fix_length(sig, TARGET_LEN))

codes = []
with open(rec_name + ".hea", 'r', errors='ignore') as f:
for line in f:
s = line.lstrip('#').strip()
if s.startswith('Dx:'):
codes = [c.strip() for c in s.split('Dx:', 1)[1].split(',') if c.strip()]
break

y = np.zeros(len(TARGET_CLASSES), dtype=np.float32)
for code in codes:
if code in CPSC9_CODES:
y[TARGET_CLASSES.index(CPSC9_CODES[code])] = 1.0
if y.sum() == 0:
no_label.append(base)
all_Y.append(y)

if (idx + 1) % 500 == 0:
print(f"  {idx + 1}/{len(mat_files)}")

X = np.stack(all_X, axis=0).astype(np.float32)   # (N, 12, 5000)
Y = np.stack(all_Y, axis=0).astype(np.float32)   # (N, 9)

print(f"\nX shape: {X.shape}, dtype: {X.dtype}")
print(f"Y shape: {Y.shape}, dtype: {Y.dtype}")

counts = dict(zip(TARGET_CLASSES, Y.sum(0).astype(int).tolist()))
official = {'NORM':918,'AF':1221,'I-AVB':722,'LBBB':236,'RBBB':918,'PVC':616,'PAC':618,'STD':1857,'STE':220}
for cls in TARGET_CLASSES:
print(f"{cls:>6s} {counts[cls]:>6d} {official[cls]:>6d} {counts[cls]-official[cls]:>+6d}")

signals_path = os.path.join(OUTPUT_DIR, "signals.npy")
labels_path  = os.path.join(OUTPUT_DIR, "labels.npy")
classes_path = os.path.join(OUTPUT_DIR, "class_names.json")

np.save(signals_path, X)
np.save(labels_path, Y)

class_names = {str(i): name for i, name in enumerate(TARGET_CLASSES)}
with open(classes_path, 'w', encoding='utf-8') as f:
json.dump(class_names, f, ensure_ascii=False, indent=2)

print(f"\n save:")
print(f"  {signals_path}  shape={X.shape}  dtype={X.dtype}")
print(f"  {labels_path}   shape={Y.shape}  dtype={Y.dtype}")
print(f"  {classes_path}")
print(f"\nclass_names.json :")
print(json.dumps(class_names, ensure_ascii=False, indent=2))

(3)download the data(Using CPSC as an example)

from clinical_ts.timeseries_utils import *
from clinical_ts.ecg_utils import *

from pathlib import Path

target_fs=100
target_root=Path("./ecg_data_processed")

raw_signals_CPSC = Path("../Biweight-CPC/data/CPSC2018_processed/signals.npy")
raw_labels_CPSC  = Path("../Biweight-CPC/data/CPSC2018_processed/labels.npy")

class_names_CPSC = ['NORM', 'AF', 'I-AVB', 'LBBB', 'RBBB', 'PVC', 'PAC', 'STD', 'STE']  

target_folder_CPSC2018 = target_root / f"customCPSC2018_fs{target_fs}"

df_CPSC, lbl_itos_CPSC, mean_CPSC, std_CPSC = prepare_custom_finetune_data(
raw_npy_path=raw_signals_CPSC,
label_npy_path=raw_labels_CPSC,
class_names=class_names_CPSC,
target_fs=target_fs,
fs=500,
channels=12,
channel_stoi=channel_stoi_default,
input_channel_labels=['I', 'II', 'III', 'aVR', 'aVL', 'aVF',
'V1', 'V2', 'V3', 'V4', 'V5', 'V6'],
target_folder=target_folder_CPSC2018,
recreate_data=True,
)

reformat_as_memmap(
df_CPSC,
target_folder_CPSC2018 / "memmap.npy",
data_folder=target_folder_CPSC2018,
delete_npys=True,
)

## Usage

### CPC pretraining

(1)original:

!python main_cpc_lightning_final.py --data ./ecg_data_processed/origin_data100 --normalize --epochs 100 --output-path=./runs/cpc/cpc_reweight_exceed  --lr 0.0001 --batch-size 32 --input-size 1000 --fc-encoder --negatives-from-same-seq-only --no-bidirectional  --no-cpc-weight --seed 42

(2)bi-cpc

!python main_cpc_lightning_final.py --data ./ecg_data_processed/origin_data100 --normalize --epochs 100 --output-path=./runs/cpc/cpc_reweight_exceed  --lr 0.0001 --batch-size 32 --input-size 1000 --fc-encoder --negatives-from-same-seq-only --no-cpc-weight --seed 42

(3)bi-weight-cpc:

!python main_cpc_lightning_final.py --data ./ecg_data_processed/origin_data100 --normalize --epochs 100 --output-path=./runs/cpc/cpc_reweight_exceed  --lr 0.0001 --batch-size 32 --input-size 1000 --fc-encoder --negatives-from-same-seq-only --cpc-threshold-m 0.1 --cpc-threshold-n 1.0 --seed 42

(4)weight-cpc:

!python main_cpc_lightning_final.py --data ./ecg_data_processed/origin_data100 --normalize --epochs 100 --output-path=./runs/cpc/cpc_reweight_exceed  --lr 0.0001 --batch-size 32 --input-size 1000 --fc-encoder --negatives-from-same-seq-only --no-bidirectional  --cpc-threshold-m 0.1 --cpc-threshold-n 1.0 --seed 42

### Other models pretraining

（1）jepa

!python main_jepa.py --data ./ecg_data_processed/origin_data100 --normalize --epochs 100 --output-path ./runs/jepa/pretrain_origin_data100 --batch-size 32 --input-size 1000 --seed 42 --jepa-patch 5 --jepa-dim 384 --jepa-depth 8 --jepa-heads 6

（2）mae

!python main_mae.py --data ./ecg_data_processed/origin_data100 --normalize --epochs 100 --batch-size 32 --input-size 1000 --seed 42 --mae-patch-time 50 --mae-wd 0.05 --output-path ./runs/mae/pretrain_origin_data100

（3）simclr

!python main_simclr.py --data ./ecg_data_processed/origin_data100 --normalize --epochs 100 --batch-size 32 --input-size 1000 --seed 42 --output-path ./runs/simclr/pretrain_origin_data100

（4）byol

!python main_byol.py --data ./ecg_data_processed/origin_data100 --normalize --epochs 100 --batch-size 32 --input-size 1000 --seed 42 --output-path ./runs/byol/pretrain_origin_data100

### CPC finetune

--data:['./ecg_data_processed/ptb_xl_fs100','./ecg_data_processed/CPSC2018_fs100','./ecg_data_processed/G12EC_10288_fs100']

--finetune-dataset=['ptbxl_all','custom9','custom30']

--fusion=['concat','new']

original/weight-cpc:pretrained:version113/194

!python main_cpc_lightning_final.py --data ./ecg_data_processed/ptb_xl_fs100 --epochs 100 --output-path ./runs/cpc/all_ptb_xl --lr 0.0001 --batch-size 32 --normalize --input-size 250 --finetune --finetune-dataset ptbxl_all --fc-encoder --pretrained ./runs/cpc/cpc_reweight_exceed/version_113/best_model.ckpt --seed 42 --no-bidirectional`

bi-cpc/bi-weight-cpc:pretrained:version163/200

!python main_cpc_lightning_final.py --data ./ecg_data_processed/ptb_xl_fs100 --epochs 100 --output-path ./runs/cpc/all_ptb_xl --lr 0.0001 --batch-size 32 --normalize --input-size 250 --finetune --finetune-dataset ptbxl_all --fc-encoder --pretrained ./runs/cpc/cpc_reweight_exceed/version_200/best_model/epoch=97-step=186591.ckpt --seed 42 --fusion concat`

### Other models finetune

(1)jepa

!python main_jepa.py --data ./ecg_data_processed/ptb_xl_fs100 --finetune --finetune-dataset ptbxl_all --normalize --epochs 100 --batch-size 32 --input-size 250 --seed 42 --jepa-patch 5 --jepa-dim 384 --jepa-depth 8 --jepa-heads 6 --pretrained ./runs/jepa/jepa_weight/version_5/jepa_pretrain_final.ckpt --output-path ./runs/jepa/all_ptb_xl

(2)mae

!python main_mae.py --data ./ecg_data_processed/ptb_xl_fs100 --finetune --finetune-dataset ptbxl_all --normalize --epochs 100 --batch-size 32 --input-size 250 --seed 42 --mae-patch-time 50 --pretrained ./runs/mae/pretrain_origin_data100/version_0/mae_pretrain_final.ckpt --output-path ./runs/mae/all_ptb_xl

(3)simclr

!python main_simclr.py --data ./ecg_data_processed/ptb_xl_fs100 --finetune --finetune-dataset ptbxl_all --normalize --epochs 100 --batch-size 32 --input-size 250 --seed 42 --pretrained ./runs/simclr/pretrain_origin_data100/version_0/simclr_pretrain_final.ckpt --output-path ./runs/simclr/all_ptb_xl

(4)byol

!python main_byol.py --data ./ecg_data_processed/ptb_xl_fs100 --finetune --finetune-dataset ptbxl_all --normalize --epochs 100 --batch-size 32 --input-size 250 --seed 42 --pretrained ./runs/byol/pretrain_origin_data100/version_0/byol_pretrain_final.ckpt --output-path ./runs/byol/all_ptb_xl

## License

This repository is a modified version of
[ecg-selfsupervised](https://github.com/tmehari/ecg-selfsupervised) and is
distributed under the GNU General Public License, version 3 (GPL-3.0-only),
unless otherwise noted. Original portions remain copyright of their original
authors; modifications and additional files are Copyright (C) 2026 Wang Chenxu.

See [LICENSE](LICENSE) for the full license text.

A copy of the upstream README is available at
[docs/upstream-README.md](docs/upstream-README.md).

This README was rewritten for this modified version by Wang Chenxu on
2026-12-25.

## Acknowledgements

Thanks to the authors of ecg-selfsupervised for releasing the original
code and pretrained models.

## References

[1]WAGNER P, STRODTHOFF N, BOUSSELJOT R, et al. PTB-XL, a large publicly available electrocardiography dataset[J]. Scientific Data, 2020, 7: 154.

[2]Liu F, Liu C, Zhao L, et al. An open access database for evaluating the algorithms of electrocardiogram rhythm and morphology abnor mality detection[J]. Journal of Medical Imaging and Health Informat ics, 2018, 8(7): 1368-1373.

[3]Alday E A P, Gu A, Shah A J, et al. Classification of 12-leadecgs: the physionet/computing in cardiology challenge 2020[J]. Physiological measurement, 2020, 41(12): 124003.
