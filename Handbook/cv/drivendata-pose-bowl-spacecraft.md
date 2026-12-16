# DrivenData — Pose Bowl: Spacecraft Detection & 6-DoF Pose Estimation Post-Mortem

> **Competition**: [Pose Bowl: Spacecraft Detection and Pose Estimation Challenge](https://www.drivendata.org/competitions/group/competition-nasa-spacecraft/) *(DrivenData / NASA; completed May 2024)*  
> **Platform**: DrivenData *(CPU-only Dockerized inference runtime)*  
> **Participation & Prize**: **`837` joined** overall (`1,625` total submissions) · **`$40,000`** prize pool  
> **Track**: CPU-Capped Object Detection, Extreme-Scale Bounding Boxes, Few-Category 6-DoF Relative Pose Estimation & Classical-Keypoint Sequence Modeling  
> **Two Tracks & Metrics**:
> - **Detection Track** ([`#260`](https://www.drivendata.org/competitions/260/spacecraft-detection/), `651` joined, `$12k`): **`25,800`** images spanning **`14–15`** spacecraft types (exactly `1` spacecraft/image). Scored by **Average Jaccard Index (IoU)** ↑.
> - **Pose Estimation Track** ([`#261`](https://www.drivendata.org/competitions/261/spacecraft-pose-estimation/), `414` joined, `$28k`): Sequential image trajectories/chains per satellite + `range.csv` (`rs`, `r0`); predict `7` values `(x, y, z, qw, qx, qy, qz)` relative to frame `0`. Scored by **Pose Error Score** $E = E_{\text{trans}} + E_{\text{rot}}$ ↓ *(sum of normalized translational & rotational pose errors)*.

---

## 1. Official Final Leaderboard (`drivendataorg/pose-bowl-spacecraft-challenge`)

### Detection Track (Average IoU ↑)
| Rank | Team / Winner | Public IoU | Private IoU ↑ | CPU Infer Time | Core Approach |
| :---: | :--- | :---: | :---: | :---: | :--- |
| 🥇 **1st** | **`Polynome team`** | **`0.9330`** | **`0.9261`** | `1 h 41 m` | `int8` `YOLOv8n → s → m` (`1280px`) cascade + FP `YOLOv8m` (`640px`) expanded-crop refiner + HFlip TTA (OpenVINO) |
| 🥈 **2nd** | **`dungnb`** | `0.9300` | `0.9226` | `1 h 40 m` | Single `YOLOv8s` (`1280px`, OpenVINO `3×` faster) + `93.8k` synthetic overlays + `150 px` pad for `>0.7` boxes |
| 🥉 **3rd** | **`agastya`** | `0.9168` | `0.9141` | `~1 h 35 m` | Single `YOLOv8s` (`1280px`, `30` ep, OpenVINO) + tuned `bbox`/`dfl` loss weights |

### Pose Estimation Track (Pose Error $E = E_{\text{trans}} + E_{\text{rot}}$ ↓)
| Rank | Team / Winner | Public $E$ | Private $E$ ↓ | CPU Infer Time | Core Approach |
| :---: | :--- | :---: | :---: | :---: | :--- |
| 🥇 **1st** | **`dylanliu`** | `1.9312` | **`1.9026`** | `~2 h 15 m` | **ORB + AKAZE + BFMatcher + RANSAC** rotations → causal decoder-only **`Chronos-T5`** (`15` fold models) + `rs` range |
| 🥈 **2nd** | **`ouranos`** | **`1.9024`** | `1.9311` | `<30 m` | `YOLOv8n` `384×384` crop → Siamese `EfficientNetB0` `(frame_0, frame_t)` predicting **only `x`** (6 others = `0`!) + causal EMA |
| 🥉 **3rd** | **`OrbitSpinners`** | `2.0016` | `1.9466` | `~10 s/traj` | **Zero training!** Pure **SIFT + BFMatcher + `USAC-ACCURATE`** (GC-RANSAC) vs. frame `0` + validity fallback |

---

## 2. Core Winning Breakthroughs

### 2.1 Detection Track: Synthetic Overlay Scaling, High-Res OpenVINO & Tight-Crop Cascades
- **100% of podium converged on `YOLOv8` @ `1280px` + OpenVINO CPU (`~3×` faster than PyTorch!)**: `agastya` measured `YOLOv8n 640` dropping **`105 min` (PyTorch) → `30 min` (OpenVINO)**, freeing CPU budget to double resolution to `1280px` for tiny distant spacecraft.
- **Synthetic space-background augmentation was the #1 gain (`dungnb`, #2)**:
  - Competition data only: Public **`0.83`** → **`+ 93,778` synthetic overlays** (`randmix`, `randmix_small` `10–64 px`, `randmix_big`, `randmix_max_size`, `add_antenna` fake white/black lines): Public **`0.9190` / Private `0.9096` (`+0.089`!)**.
  - `+ 3,117` external CVPRW 2021 AI4Space `SatelliteDataset`: **`+0.003` Pub / `+0.005` Priv**.
  - **`+ 150 px` border padding when `max(w/W, h/H) > 0.7`**: **`+0.003` Pub & Priv** — directly fixes YOLO's well-known regression degradation when a single close-up object fills the frame!
- **Confidence-gated `int8` cascade + crop refiner (`Polynome`, #1)**: Ran `int8` `YOLOv8n` → fallback `YOLOv8s` (`conf=0.3`; accept directly if `>0.9`, else crop expanded by `0.75`, run unquantized `YOLOv8m 640` refiner + HFlip TTA, merge via `conf/(conf+conf2)`) → fallback `YOLOv8m` (`conf=0.01`, accept `>0.5`, else refine). Pretrained the refiner on **`~300,000` synthetic images** (Kandinsky-3 Earth/Mars/Moon/space backgrounds + provided no-background spacecraft cutouts, `30` ep), then fine-tuned `100` ep on cropped competition images. *(Dropping `s`/`m` saved `~2×` speed at `~1–2%` IoU cost.)*
- **Loss-weight tuning & disjoint CV (`agastya`, #3)**: 10-fold CV with **non-overlapping `background_id` and `spacecraft_id`**; tuning `bbox` and `dfl` loss weights added **`+0.015` CV & LB**.

### 2.2 Pose Track: Classical Keypoints + Sequence Transformer Crushed End-to-End CNNs
- Because only a handful of distinct spacecraft categories exist, **direct end-to-end CNN pose regression severely overfit**! Every top-3 team used **frame-to-frame / relative-to-frame-0 geometry**:
- **`dylanliu` (#1, `1.9026` Priv)**:
  1. Reset frame `0` as `(0, 0, 0)` and identity quaternion `(1, 0, 0, 0)`. Extracted **ORB + AKAZE** keypoints → `BFMatcher` → **RANSAC** homographic rotations across consecutive frames, converting raw images into low-dimensional rotation sequences.
  2. Fed embedded rotations + range `rs` into **causal decoder-only `Chronos-T5`** (`use_cache=True`, `past_key_values` — zero future leak; ensemble of `3` tiny + `5` mini + `5` small + `2` base across `5` **spacecraft-type-grouped** folds).
  3. **Physics-consistent quaternion translation parameterization**: Predict unit quaternion `q` and small residual `loc_offset`; compute `rotate_vector_by_quaternion([-r0, 0, 0], q) - [-r0, 0, 0] + loc_offset`. Trained with exact metric loss + `alignment_penalty` + `range_penalty`.
  4. **Quaternion-delta sequence augmentations**: (`p=0.4`) decompose trajectory into unit directions + frame-to-frame delta quaternions, **shuffle step order**, and recompose at simulated lengths; (`p=0.6`) randomly reverse (`p=0.5`) and drop the first `0–50%` frames, re-zeroing the new start frame!
- **`ouranos` (#2, `1.9311` Priv — brutal variance-reduction lesson!)**: Predicting all `(x, y, z)` improved local CV yet **hurt Public & Private LB**! Cropping `384×384` around `YOLOv8n` center and training a Siamese `EfficientNetB0` `(frame_0, frame_t)` to predict **only `x`** (setting the other `6` high-variance coordinates to **`0`**!) + causal EMA (`0.9·pred + 0.1·prev`) + `clip(0, 400)**1.02` won 2nd in `<30 min` CPU.
- **`OrbitSpinners` (#3, `1.9466` Priv)**: Zero-training **SIFT + `BFMatcher` + `USAC-ACCURATE`** against frame `0` with a sanity check falling back to a heuristic when pose jump breaks matching (`~10 s/trajectory` on `3` CPU cores / `4 GB` RAM).

---

## 3. Empirical Negative Results & What Failed

| Tested Hypothesis | Observed Outcome | Root Cause |
| :--- | :--- | :--- |
| **End-to-end CNN (`ResNet`) pose regression** (Pose #1) | Severe overfitting | Only `~14–15` spacecraft geometries exist; CNNs memorize training satellite textures instead of generalizing relative 3D motion. |
| **Predicting `(x, y, z)` instead of `x` alone** (Pose #2) | Improved local CV, **hurt Public & Private LB** | Under high noise/unseen spacecraft and severe metric penalty on wild predictions, shrinking weakly-identifiable axes toward `0` beats noisy regression. |
| **Larger `T5` (`mini/small/base`) vs. `tiny`** (Pose #1) | Minimal gain over `tiny` alone | Sequence feature dimensionality is tiny and training trajectories are scarce. |
| **`YOLOv8n 640px` & Knowledge Distillation** (Det #3) | "Very poor" IoU; KD gave no gain | Tiny distant spacecraft vanish at `640px`; `1280px` + OpenVINO was decisive. |
| **`YOLOv8+YOLOv9` custom fusion & `DeepSparse`** (Det #1) | Fusion too slow for CPU cap; `DeepSparse` ineffective | OpenVINO beat PyTorch & DeepSparse cleanly on the competition CPU. |
| **DL dense matching / depth / SIFT+BRISK** (Pose #1, #3) | SIFT/BRISK no better than ORB+AKAZE (#1); DL dense matchers dropped (#3) | CPU runtime caps and extreme illumination/domain shifts favored lean classical keypoints (`ORB/AKAZE/SIFT`) + `RANSAC`/`USAC-ACCURATE`. |

---

## 4. Verified Primary Sources
- **Official Challenge, Blog & Winners Repo**: [DrivenData Group](https://www.drivendata.org/competitions/group/competition-nasa-spacecraft/) · [Winner Blog](https://drivendata.co/blog/posebowl-winners) · [GitHub (`drivendataorg/pose-bowl-spacecraft-challenge`)](https://github.com/drivendataorg/pose-bowl-spacecraft-challenge)
