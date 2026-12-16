# Solafune — Field Area Segmentation: Sentinel-2 Panoptic Quality & 3-Class Watershed Post-Mortem

> **Competition**: [Field Area Segmentation](https://community.solafune.com/competitions/d91572d9-1680-4b9e-b372-25e71093f81a) *(Solafune; closed Aug 27, 2024)*  
> **Platform**: Solafune  
> **Participation & Prize**: **`586` competitors** (`2,606` entries) · **`$12,000` USD**  
> **Track**: Extreme Small-`N` (`50` images!) Sentinel-2 Agricultural Parcel Delineation, 3-Class `(field, edge, contact)` Watershed, Panoptic Quality (`PQ`) & Stage-2 False-Positive Polygon Filtering  
> **Dataset**: Only **`50` train** (`1.2 GB`) + **`50` test** (`1.2 GB`) Sentinel-2 median cloud-masked composites (`2022/1/1–2024/3/1`, `13` bands `B1–B12` incl. `B8A` in overview; all top writeups fed **`12` channels**).  
> **Evaluation Metric**: **Panoptic Quality (PQ)** ↑ (Kirillov et al., CVPR 2019) — jointly combines Segmentation Quality (mean matched polygon IoU) × Recognition Quality (`F1` at IoU `> 0.5`), **heavily penalizing both missed and false-positive polygons!**

---

## 1. Official Final Top-4 Leaderboard

| Rank | Competitor | Public PQ | Private PQ ↑ | Core Pipeline |
| :---: | :--- | :---: | :---: | :--- |
| 🥇 **1st** | **`motokimura`** | `0.5060` | **`0.540533`** | `4× 5`-fold `12`-ch U-Nets (`field/edge/contact`) → **Watershed (`3×`)** → **25-model LightGBM FP filter** (`58` feats) |
| 🥈 **2nd** | **`yu4u`** | `0.505077` | `0.536631` | *(No public writeup posted; only `1` entry!)* |
| 🥉 **3rd** | **`iakiy`** | `0.4933` | `0.523056` | `5`-fold **`Panoptic FPN (R101-FPN)`** + `3× 1D-CNN (12→3ch)` + GloCAB/EuroCrops + **area-routed multi-window infer** |
| **4th** | **`SallutekKrsw`** | `0.4892` | `0.5164` | Custom **`HRNet`** (`field` + dilated-masked boundary) + **`~30k` SSL4EO-S12 PL pretrain** + small-polygon drop |

---

## 2. Core Winning Breakthroughs

### 2.1 The 3-Class `(field, edge, contact)` Watershed Ladder (`motokimura`, #1, `0.5405`)
Adapted from classic SpaceNet-4/6 & DSB 2018 recipes, `#1` trained `4` `5`-fold `12`-channel U-Nets (`maxvit_small_tf_512.in1k` at `2×` & `3×`, `tf_efficientnetv2_m` at `2×`, `tf_efficientnetv2_l` at `2×`; D4 TTA; Optuna weights `0.35 : 0.27 : 0.20 : 0.18`; checkpointed on **mean soft Dice** because exact PQ was too slow per epoch!). Watershed used **`field · (1 − edge) · (1 − contact)`** seeds at `3×` upsampled resolution, followed by a **25-model LightGBM FP polygon classifier** (`58` features: `32` morphological + `24` 12-band stats + `2` mask stats).

| `motokimura` CV / LB Ablation | CV PQ | Public / Private PQ | $\Delta$ CV |
| :--- | :---: | :---: | :---: |
| `maxvit_small` `1×` `field`-only + single thr | `0.4325` | — | — |
| `maxvit_small` `1×` `field`-only + **watershed (no edge!)** | **`0.4105`** | — | **`−0.0220`** *(hurts!)* |
| `maxvit_small` `1×` `3`-cls + single thr | `0.4397` | — | `+0.0072` |
| `maxvit_small` `1×` **`field + edge` + watershed** | **`0.4986`** | — | **`+0.0661`** *(massive!)* |
| `maxvit_small` `1×` `3`-cls + watershed *(tiny seeds vanish at `1×`!)* | `0.4977` | — | `−0.0009` |
| `maxvit_small` **`2×` `field + edge`** vs. **`2×` `3`-cls** | `0.5269` → **`0.5302`** | — | **`+0.0325`** *(upsampling unlocks `contact`!)* |
| `maxvit_small` **`3×` `field + edge`** vs. **`3×` `3`-cls** | `0.5280` → **`0.5305`** | — | `+0.0003` |
| `effnetv2_m` `2×` / `effnetv2_l` `2×` | `0.5240` / `0.5147` | — | *diversity* |
| `4`-model (`20`-ckpt) U-Net + watershed ensemble | `0.5480` | `0.5023` / `0.5353` | **`+0.0175`** |
| **`+ 25-model LightGBM FP polygon filter` (`58` feats)** | **`0.5525`** | **`0.5060` / `0.5405`** | **`+0.0045` (`+0.0052` Priv!)** |

*(Contrast directly with [Tree Canopy Detection](solafune-tree-canopy-detection.md): **under PQ (`F1`-based), Stage-2 LightGBM FP filtering gained `+0.0052` Priv** — whereas under **mAP**, Stage-2 GBDT FP filtering **hurt**! Always match FP pruning to whether the metric penalizes extra low-confidence instances!)*

### 2.2 Area-Routed Multi-Window Panoptic FPN & `12→3` Learnable Adapter (`iakiy`, #3, `0.5231`)
- To reuse a standard ImageNet-pretrained `Panoptic FPN (R-101-FPN 3×)` without replacing the 3-channel stem, `#3` prepended **`3` `1D-CNN` layers projecting `12 → 3` channels** (bands clipped `(0, 6000)`), and augmented the `50` tiles with external Sentinel-2 parcels (**GloCAB** `88 × 1000×1000` + **EuroCrops FR** `10 × 1000×1000`) + `2×2` Mosaic.
- **Scale-matched multi-window inference (`400/300/200/150 px` × `7`-TTA × `5` folds = `140` passes/img)**:
  1. **Drop boundary-touching polygons** (avoids sliced partials), `area < 36`, `aspect_ratio > 16`.
  2. **Window-to-area routing**: `150 px` keeps only `area < 20²`; `200 px` keeps all; `300 px` keeps `area > 48²`; `400 px` keeps `area > 64²` → NMS `iou_thr=0.1`.
  3. **Area-tiered confidence thresholds** (stricter on tiny noisy parcels!): `>= 0.83` (`area < 20²`), `>= 0.75` (`20² ≤ area < 32²`), `>= 0.70` (`area >= 32²`).

### 2.3 Massive Unlabeled EO Pseudo-Label Pretraining (`SallutekKrsw`, #4, `0.5164`)
- Custom `HRNet` (`256×256 → 512×512`) predicting `field` + **dilated-field-masked boundary** (`field_thr=0.6, boundary_thr=0.5`) + slight polygon expansion.
- **Verified LB gains**: Pretraining on **`~30,000` pseudo-labeled `SSL4EO-S12` Sentinel-2 images (`+0.015` LB!)**, small-polygon removal (`+0.010`), attention (`+0.005`), TTA (`+0.005`).

---

## 3. Empirical Negative Results & What Failed

| Tested Hypothesis | Observed Outcome | Root Cause |
| :--- | :--- | :--- |
| **Watershed on `field`-only mask (no `edge` channel)** (#1) | **`0.4325 → 0.4105` CV (`−0.0220`)** | Without an explicit boundary/edge inhibitor, distance-transform watershed over-splits and mis-merges irregular touching fields. |
| **Adding `contact` channel at `1×` native resolution** (#1) | `0.4986 → 0.4977` CV *(helped only at **`2×–3×`**: `0.5269 → 0.5302`)* | On `10 m` Sentinel-2, small parcel interiors vanish when eroded by both `edge` and `contact` at `1×`; **upsample `2×–3×` first!** |
| **NDVI / EVI indices, Focal loss, & larger models** (#4) | Ineffective | Mirrors [The BioMassters](drivendata-the-biomassters.md) — `12`-band pretrained nets already extract nonlinear spectral ratios; larger backbones overfit `N=50`. |
| **Exact PQ for epoch-level checkpointing** (#1) | Too slow | Use fast **mean soft Dice** for checkpoint selection, and run full PQ only during watershed/LightGBM post-processing tuning. |

---

## 4. Verified Primary Sources
- **Competition**: [Solafune — Field Area Segmentation](https://community.solafune.com/competitions/d91572d9-1680-4b9e-b372-25e71093f81a)
- **1st (`motokimura`)**: [Discussion Topic](https://community.solafune.com/competitions/d91572d9-1680-4b9e-b372-25e71093f81a?menu=discussion&tab=&id=&topicId=04c3194f-0ac1-4927-823e-210bb3665b01)
- **3rd (`iakiy`)**: [Discussion Topic](https://community.solafune.com/competitions/d91572d9-1680-4b9e-b372-25e71093f81a?menu=discussion&tab=&id=&topicId=8c360483-d821-4882-8065-42d39108645d)
- **4th (`SallutekKrsw`)**: [Discussion Topic](https://community.solafune.com/competitions/d91572d9-1680-4b9e-b372-25e71093f81a?menu=discussion&tab=&id=&topicId=6f0de2dd-8fc4-4e7b-a857-a3e6860904d4)
