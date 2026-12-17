# Cross-Evaluation of Time-Frequency Representations and Vision Model Architectures for Drum Sound Classification

Code and dataset manifest for the paper of the same title.

The paper compares three time-frequency representations (STFT, CWT, CQT) with four vision backbones
(U-Net, ResNet-101, Swin Transformer, Vision Transformer) on 50 ms drum segments, in single-label and
multi-label classification. This repository holds

- the scripts that build the dataset from the 29kSamplesDrumsDataset,
- the manifest of the dataset used in the paper (`dataset/manifest.csv`),
- the training code with the input transforms, the class weights, and the run script with the five seeds.

## Requirements

Python 3 and the packages listed in `requirements.txt`.

```
pip install -r requirements.txt
```

The pre-trained weights of ResNet-101, the Swin Transformer, and the Vision Transformer are downloaded by
torchvision and timm at the first run.

## Data

The audio is not part of this repository, and the code does not download it. The dataset is built from the
29kSamplesDrumsDataset, which has to be obtained from its Zenodo page:

1. Open https://zenodo.org/records/4958592 (DOI 10.5281/zenodo.4958592, CC BY 4.0) and download
   `29kSamplesDrumsDataset.zip` (941.6 MB).
2. Unpack it into a folder named `zenodo` at the top of this repository.

```
mkdir zenodo
unzip 29kSamplesDrumsDataset.zip -d zenodo
```

The scripts look for the class folders (`cr`, `hh`, `sd`, `kd`, and the others) below the folder given as
`--zenodo-root`. In our copy, they lie under `zenodo/29kSamplesDrumsDataset/`, for example
`zenodo/29kSamplesDrumsDataset/cr/cr_1167.wav`, and the source paths in `dataset/manifest.csv` are relative
to that `zenodo` folder. If the archive is kept elsewhere, give that folder as `--zenodo-root` in the three
commands below. Each script stops with a message when it does not find the archive.

## Building the dataset

```
python3 dataset/partition.py --zenodo-root zenodo --out partition
python3 dataset/onsets.py --data partition --zenodo-root zenodo --out onsets
python3 dataset/build.py --data partition --zenodo-root zenodo --onsets onsets/onsets.csv --out segments
```

1. `partition.py` takes the 19 classes with one instrument or a pair of instruments and forms the stroke
   groups, that is, the files that share a position across the recording blocks of a class. It assigns each
   group to the training, validation, or test partition, 60/20/20 by position within each run, so that all
   microphone versions of a stroke lie in one partition. It also fixes which clips are augmented and which
   pairs are mixed. Its own cut of the clips in `partition/` is not used further. The next two steps read
   `partition/meta/manifest.csv`, `groups.csv`, and `split.json`.
2. `onsets.py` measures the attack time of every source file and writes `onsets/onsets.csv`.
3. `build.py` cuts every clip as a 50 ms segment that starts 2 ms before the attack, takes the silence
   segments from the window before the attack, applies the augmentation and the mixing, and writes the
   segments to `segments/` with `segments/meta/manifest.csv` and `segments/meta/split.json`.

The dataset of the paper has 37,995 segments of 2,205 samples at 44.1 kHz. The 13,995 segments of the seven
single-label classes are used in the single-label setting and all segments in the multi-label setting.

The first four characters of a file name give the class: `0000` silence, `0001` crash, `0002` hi-hat,
`0006` snare, `0008` tom, `0011` kick, `0012` ride. A pair carries both numbers, for example `0106` for
crash and snare and `1112` for kick and ride.

## Manifest

`dataset/manifest.csv` lists the clips of the dataset used in the paper, one row per clip. `build.py`
writes a table of the same form.

| Column | Content |
| --- | --- |
| `file` | file name of the clip |
| `code` | class code |
| `split` | `train`, `val`, or `test` |
| `kind` | `original` (recorded stroke of one instrument), `real` (recorded pair), `synth` (synthesized pair), `silence`, or `aug:gain`, `aug:noise`, `aug:band` (augmented copy) |
| `sources` | source files in the Zenodo archive, two files joined by a vertical bar for a synthesized pair |
| `groups` | stroke group of each source file, written as folder, run, and position |
| `onset_ms` | attack time in the source file, for recorded clips and silence |
| `seg_start_ms` | start of the segment in each source file |
| `mix_gain_db`, `mix_offset_ms` | level difference and onset offset of the two components of a synthesized pair |

## Training

```
bash scripts/run_all.sh segments
```

This starts the 200 runs of the paper, one after another.

- `main`: four backbones, three representations, and five seeds in both settings (120 runs)
- `controls`: the seven control inputs on the Vision Transformer (70 runs)
- `scratch`: ResNet-101 on the STFT from random initialization (10 runs)

The stages can be given after the dataset folder, for example `bash scripts/run_all.sh segments main`.
`SEEDS`, `DEVICE`, and `WORKERS` are read from the environment. By default, the seeds are 0 to 4 and the GPU
with the most memory is used. A run that has finished is skipped when the script is started again, and an
interrupted run continues from its last epoch.

Each run writes to `results/<single|multi>/<model>_<input>_seed<n>/`, with `_scratch` after the input for
the runs from random initialization:

- `best.pth`: weights at the lowest validation loss
- `last.pth`: state after the last epoch
- `epoch_log.csv`: loss and accuracy per epoch
- `run.json`: settings of the run

The output of each run is kept in `results/logs/`.

One configuration can be trained directly:

```
python3 run.py --model vit --label-mode multi --transform stft --seed 0 \
    --base-dir segments --split-file segments/meta/split.json --save-dir results/multi/vit_stft_seed0
```

The settings are those of `config.py`: Adam with a learning rate of 1e-4 and a weight decay of 1e-4, a batch
size of 16, at most 50 epochs, and early stopping after five epochs without a lower validation loss. In the
multi-label setting, the loss gives a positive weight of 1.5 to the crash and the hi-hat
(`data/labels.py`), and the U-Net is trained with an additional reconstruction loss.

## Inputs and backbones

| `--transform` | Input in the paper |
| --- | --- |
| `stft` | STFT |
| `cwt` | CWT |
| `cqt` | CQT |
| `mel` | Log-Mel |
| `stft512` | Linear STFT |
| `stft_hipool` | Pooled STFT |
| `cwtlog` | Log-spaced CWT |
| `cqt_short` | Short-filter CQT |
| `stft_band` | Band-limited STFT |
| `stft_reflect` | Reflect-padded STFT |

Every input is computed from the segment at 22.05 kHz and has 128 by 1024 values (`data/transforms.py`).
The inputs are computed once and stored under `cache/`, which takes about 5 GB per input for the
multi-label set and 1.8 GB for the single-label set. With `--cache-dir none`, they are computed during
training instead.

| `--model` | Backbone |
| --- | --- |
| `unet` | U-Net |
| `resnet` | ResNet-101 (torchvision) |
| `swinb` | Swin Transformer (timm `swinv2_base_window8_256`) |
| `vit` | Vision Transformer (timm `vit_base_patch16_224`) |

## Files

```
run.py                  training of one configuration
config.py               training settings
scripts/run_all.sh      all runs of the paper
data/transforms.py      the ten inputs
data/labels.py          class codes, label vectors, class weights
data/datasets.py        dataset classes
data/cache.py           cache of the inputs
models/factory.py       the four backbones
engine/                 training loop, loss, checkpoints
utils/seed.py           seeding
dataset/archive.py      check that the downloaded archive is in place
dataset/partition.py    stroke groups and partitions
dataset/onsets.py       attack times
dataset/onset_rule.py   attack detection used by onsets.py and build.py
dataset/build.py        segments, silence, augmentation, mixing
dataset/manifest.csv    manifest of the dataset used in the paper
```


---

Copyright (c) 2026 Hyewon Cho
