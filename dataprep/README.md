# dataprep: extra data (CURE-TSR) and fine-tuning (Member 1, extra work)

Not part of a numbered issue. It tests the classifier on harder conditions than GTSRB (blur, rain, darkness) and on the CARLA sample, and tries to fine-tune it. **Nothing here changes `common/` or anyone else's files. The result of this work is the final classifier described in [`classifier/README.md`](../classifier/README.md) (`Classifier/best_carla.pt` on the Drive).**

## Files

| File | What it does |
|---|---|
| `extract_cure.py` | Extracts only the wanted signs from `CURE-TSR.zip` (a zip inside a zip, no temporary copy). Resumable. |
| `mapping_cure_tsr.csv` | CURE sign type to GTSRB id, with a confidence note. 6 types map, speed limit is detector only, 7 are excluded. |
| `build_cure_manifest.py` | Scans the extracted images and writes `data/manifests/cure_tsr_manifest.csv` with a reproducible split. |
| `check_manifest.py` | Fails if a base image is in two splits, a file is missing or an id is outside 0 to 42. |
| `eval_cure.py` | Runs a classifier on CURE-TSR with no training; accuracy by challenge, level and class. |
| `eval_carla.py` | Runs a classifier on the CARLA crops; accuracy by class, shape (round, rectangle), distance, size. |
| `synth_plates.py` | Makes synthetic US-style rectangular speed limit plates (numbers 20 to 120) for training only. Deterministic, `.npz` output, not in git. |
| `../classifier/finetune.py` | Fine-tunes a classifier on GTSRB + CURE (+ CARLA crops, + synthetic plates). Options `--carla-holdout TOWN` (validate on a held-out CARLA town) and `--synth FILE`. Never reads a test split. |

## Data (not in git, shared through the Drive)

CURE-TSR is in `datasets/CURE-TSR_raw/` next to the repository: `Real_Train`, `Real_Test`, `Unreal_Train`, `Unreal_Test`, one folder per challenge (type and level 1 to 5). The file name is `sequence_sign_challenge_level_index.bmp`. **Every base image exists in about 60 challenge versions**, so the split is made by base image, never by file. `index` restarts in every part, so the group is `part + sign + index`.

| CURE code | Sign | GTSRB id | Confidence |
|---|---|---|---|
| 06 | stop | 14 | high |
| 13 | yield | 13 | high |
| 12 | no_entry | 17 | high |
| 03 | no_overtaking | 9 | high (no Real_Test images) |
| 08 | hump | 22 | medium |
| 02 | goods_vehicles | 16 | medium |
| 01 | speed_limit | none | value is not in the file name, detector only |

Splits: the official `*_Test` parts are the test split; `*_Train` is split 80/20 into train/val by a hash of the group and the seed (`--ratios`, `--seed`), so adding data later does not move old groups. Real and Unreal are always reported separately.

## Run (from the repository root)

```
python dataprep/extract_cure.py --zip <CURE-TSR.zip> --out ../datasets/CURE-TSR_raw
python -m dataprep.build_cure_manifest --raw ../datasets/CURE-TSR_raw
python -m dataprep.check_manifest --raw ../datasets/CURE-TSR_raw
python -m dataprep.eval_cure --raw ../datasets/CURE-TSR_raw [--source cure_unreal] [--weights <best.pt>]
python -m dataprep.eval_carla --carla ../datasets/carla_sample_200/carla [--weights <best.pt>]
python -m classifier.finetune --name ft_cure_plain --cure-raw ../datasets/CURE-TSR_raw --p-blur 0 --p-small 0
```

Results of other weights are saved under the run folder name, so the baseline is never overwritten.

## Results (validation chose the epochs; the test sets were only scored, never used to choose)

All challenges / no challenge, CURE test sets:

| Model | Real | Unreal | GTSRB val |
|---|---|---|---|
| `best.pt` (official, GTSRB only) | 70.4 / 87.7 | 60.8 / 82.0 | 99.73 |
| `ft_aug_only` (extra augmentation, no CURE) | 71.2 / 89.3 | 62.0 / 81.0 | 99.60 |
| `ft_cure` (CURE + extra augmentation) | 92.9 / 99.2 | 98.9 / 99.6 | 99.59 |
| `ft_cure_plain` (CURE, no extra augmentation) | 93.1 / 99.2 | 98.8 / 99.5 | 99.62 |
| `ft_hidden` (CURE without Rain, GaussianBlur, LensBlur) | 93.0 / 99.0 | 96.2 / 99.6 | 99.63 |

Hidden-condition test (accuracy on conditions the model never saw in training):

| Test | `best.pt` | `ft_cure` (saw it) | `ft_hidden` (did not) |
|---|---|---|---|
| Real, Rain | 70.1 | 97.2 | 98.1 |
| Real, Gaussian blur | 40.8 | 85.3 | 84.8 |
| Real, Lens blur | 47.3 | 82.1 | 82.3 |
| Unreal, Rain | 42.8 | 98.1 | 92.3 |

CARLA sample (136 crops, clear weather only, never trained on):

| Model | Overall | Speed limit 30 (round) | Speed limit 60 (round) | Speed limit 60 (rectangle) | Stop |
|---|---|---|---|---|---|
| `best.pt` | 66.2 | 98.4 | 35.7 | 0 | 100 |
| `ft_aug_only` | 58.8 | 100 | 9.5 | 0 | 100 |
| `ft_cure` | 59.6 | 100 | 11.9 | 0 | 100 |
| `ft_cure_plain` | 56.6 | 100 | 2.4 | 0 | 100 |

## What we learned

- The robustness comes from the CURE images, not from the extra augmentation (`ft_aug_only` is about +1 point; `ft_cure_plain` equals `ft_cure`).
- It generalizes: models that never saw rain or blur improve on them almost as much (`ft_hidden`).
- It does **not** fix CARLA's speed limits. CARLA's round 60 and its US rectangular speed limits look different from GTSRB's; every model fails them (most round 60s are predicted as 50, with low confidence). The 42 round-60 crops likely come from only a few physical signs, so the differences between models there are not reliable. CARLA's own crops are needed (M3-04), or synthetic ones.
- Limits: CURE Real and Unreal test sets are in the same domain as their train parts, and the CARLA sample is small and clear weather only. CURE test sets were scored several times (never used to choose anything).

## Decision

`classifier/weights/best.pt` (run `opt_adam`) stays the official model. `ft_cure_plain` is the candidate. The decision is made on the full CARLA test split once M3-04 is done (all four weathers, round and rectangular signs); if a candidate becomes final, M1-06 must be repeated and the report must say the GTSRB test set was used twice.
