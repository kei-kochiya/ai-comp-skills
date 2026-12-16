# Solafune — Tree Canopy Detection: Multi-GSD Instance Segmentation Post-Mortem

> **Competition**: [Tree Canopy Detection](https://community.solafune.com/competitions/26ff758c-7422-4cd1-bfe0-daecfc40db70) *(Solafune; closed Feb 17, 2026)*  
> **Platform**: Solafune  
> **Participation & Prize**: **`603` competitors** (`4,950` entries) · **`$12,000` USD**  
> **Track**: Geospatial Multi-GSD Aerial Instance Segmentation (`individual_tree` & `group_of_trees`), Strict High-IoU (`0.75`) Metric, Weighted Sampling, Box-First Decoupled Refinement & SAHI Tiling  
> **Dataset**: **`150` train RGB images** (`375.7 MB`) + **`150` eval RGB images** (`372.0 MB`; Public LB `~35%`) spanning **`5` spatial resolutions (GSD)** (`10, 20, 40, 60, 80 cm`) and **`5` scene types** (`agriculture_plantation`, `urban_area`, `industrial_area`, `rural_area`, `open_field`).  
> **Evaluation Metric**: **Weighted mAP @ IoU `0.75`** ↑ — heavily emphasizing coarse-resolution & plantation scenes!
> - *Resolution weights*: `10 cm: 1.00`, `20 cm: 1.25`, `40 cm: 2.00`, `60 cm: 2.50`, **`80 cm: 3.00`**.
> - *Scene weights*: **`agriculture_plantation: 2.00`**, `urban_area: 1.50`, `industrial_area: 1.25`, `rural_area/open_field: 1.00`.

---

## 1. Official Final Top-5 Leaderboard

| Rank | Competitor | Public (`~35%`) | Private ↑ | Shakeup | Core Pipeline |
| :---: | :--- | :---: | :---: | :---: | :--- |
| 🥇 **1st** | **`Akima`** | `0.582230` *(#1)* | **`0.591945`** | `0` | `5`-fold `YOLO9e-seg + YOLO26x-seg` × `3` target setups (OAM-TCD pretrain, `1536px`) + `WBF + Mask Avg` |
| 🥈 **2nd** | **`TheShrike`** | `0.574920` *(#2)* | `0.587025` | `0` | Stage-1 `YOLO11/12/26` WBF boxes → Stage-2 **`Mask R-CNN R101-FPN + DCNv2` RPN Bypass** (`mask_size=56`) |
| 🥉 **3rd** | **`motokimura`** | `0.535508` *(#7)* | `0.560197` | **`+4`** | *(No public writeup posted; only `17` entries)* |
| **4th** | **`MKishi`** | `0.539804` *(#6)* | `0.559089` | `+2` | `YOLO11 + YOLO26` `6`-scale TTA WBF → **fine-tuned `SAM2`** (retry scaled box if score `< 0.52`) |
| **5th** | **`xie233`** | `0.551838` *(#3)* | `0.556636` | `−2` | Single **`FlashInternImage-B + Mask R-CNN`** (OAM-TCD pretrain) + **SAHI (`704×704`, overlap `0.4`)** |

---

## 2. Core Winning Breakthroughs

### 2.1 External Pretraining + 3-Target-Setup Decomposition (`Akima`, #1, `0.5919`)
- With only **`150` training images**, pretraining on the external **OAM-TCD** tree-canopy dataset (`restor/tcd`) and training at **`1536px`** (`bs=4`, custom Ultralytics checkpoint fitness **`0.5·mAP50-95 + 0.5·mAP75`** to match IoU `0.75`!) were massive.
- Trained **`3` distinct target setups** per fold (`2`-class joint, `individual_tree`-only, `group_of_trees`-only) — blending all `3` via **WBF (`score_thr=0.05`) + Mask Averaging (`>= 0.5`)** + multi-scale TTA (`1536/2048` + flips) + bottom `1st`-percentile area filter.
- **Verified ablation ladder (Public → Private)**:

| Progression Step | Public | Private ↑ | $\Delta$ Priv |
| :--- | :---: | :---: | :---: |
| Public baseline notebook | `0.2595` | `0.2822` | — |
| `YOLOv11x-seg` 1-fold (`5`-fold: `0.3442 → 0.3517`) | `0.3083` | `0.3329` | `+0.0507` |
| `+ OAM-TCD pretrain` (1-fold) | `0.3546` | `0.3738` | **`+0.0409`** |
| `+ 2-model` (`0.3975`) → **`+ 3-target-setup` (1-fold)** | `0.4332` | `0.4432` | **`+0.0694`** |
| `+ TTA (1536/2048 + flips)` | `0.4617` | `0.4717` | `+0.0285` |
| Switch to **`YOLO9e-seg` 1-fold + pretrain** | `0.4201` | `0.4262` | *(`+0.0524` vs v11x!)* |
| `YOLO9e-seg` 1-fold 3-setup + TTA → **`5`-fold** | `0.5697` | `0.5775` | **`+0.1513`** |
| **`YOLO9e-seg + YOLO26x-seg` 5-fold final** | **`0.5822`** | **`0.5919`** | **`+0.0144`** |

### 2.2 Decoupled Box-First → High-Res Mask R-CNN RPN Bypass / Fine-Tuned `SAM2` (`#2`, `#4`)
- **`TheShrike` (#2, `0.5870`)**: Fused multi-scale `1024px` `YOLO11/12/26 (m/l/x)` boxes with WBF (`iou_thr=0.60, pre_filter_score_thr=0.05`), then bypassed the RPN of a **high-resolution `Mask R-CNN` (`R101-FPN + DCNv2` in backbone stages 2–4 only, `roi_layer.output_size=28, mask_size=56`, `1500×1500` / `768×768` crop)** + `soft_nms (IoU 0.5, score_thr=0.001)`. Crucially, **mirrored the competition metric weights in the data sampler**: **`3.0×`** on `80 cm` GSD and **`2.0×`** on `agriculture_plantation`!
- **`MKishi` (#4, `0.5591`)**: Fused `YOLO11 + YOLO26 (s–x)` `6`-scale TTA (`896..1536`) boxes (trained across blurred, low/high-res, scene-specific, and copy-paste subsets) into **fine-tuned `SAM2`** — with a **confidence-triggered scaled-box retry** whenever SAM2's mask score fell **`< 0.52`**.
- **`xie233` (#5, `0.5566`)**: Single OAM-TCD-pretrained **`FlashInternImage-B + Mask R-CNN`** + **SAHI tiled inference** (`704×704`, overlap `0.4`, `4` scales `1792..2560` + `3` flips) — **SAHI alone lifted `~0.52 → ~0.55` (`+0.03`)** on dense multi-GSD canopies!

---

## 3. Empirical Negative Results & What Failed

| Tested Hypothesis | Observed Outcome | Root Cause |
| :--- | :--- | :--- |
| **GBDT (`LightGBM`/`CatBoost`) OOF false-positive filtering** (#4) | **Worsened mAP** | Unlike Panoptic Quality / F1, **mAP @ `0.75` heavily rewards recall** and ranks detections continuously; hard-dropping low-confidence TPs destroys AP area (keep `score_thr = 0.001–0.05`!). |
| **`Cascade R-CNN` / `Cascade Mask R-CNN`** (#2, #5) | **`~0.02` worse** (#2); "significantly worse" (#5) | Over-iterated box refinement overfits fuzzy/overlapping tree-crown boundaries at `N=150`. |
| **`DCNv2` inside the Mask Head** (#2) | Dropped score | Keep `DCNv2` in backbone stages `2–4` only; deformable mask heads distort high-IoU `0.75` boundaries. |
| **Zero-shot `SAM2 Hiera-Base+`** (#2) | Only **`0.52–0.53`** (vs. `0.587` fine-tuned RPN-bypass) | Zero-shot `SAM2` confuses `individual_tree` vs. `group_of_trees` boundary definitions; must fine-tune (#4). |
| **`DINOv3`** (#4), **`RF-DETR`/`RT-DETR`/`YOLOX`/`RTMDet`** (#2) | `DINOv3` worsened score; DETRs/YOLOX slower/worse than Ultralytics YOLO | At `N=150` dense tiny canopies + IoU `0.75`, Ultralytics YOLO + OAM-TCD pretraining or `Mask R-CNN RPN bypass` had superior localization precision. |

---

## 4. Verified Primary Sources
- **Competition**: [Solafune — Tree Canopy Detection](https://community.solafune.com/competitions/26ff758c-7422-4cd1-bfe0-daecfc40db70)
- **1st (`Akima`)**: [Discussion Topic](https://community.solafune.com/competitions/26ff758c-7422-4cd1-bfe0-daecfc40db70?menu=discussion&tab=&id=&topicId=3bfe3759-f1f7-44b3-9f6f-3f90b96d04c5) · [OAM-TCD Dataset](https://huggingface.co/datasets/restor/tcd)
- **2nd (`TheShrike`)**: [Discussion Topic](https://community.solafune.com/competitions/26ff758c-7422-4cd1-bfe0-daecfc40db70?menu=discussion&tab=&id=&topicId=acd98b6a-38af-46e2-94cc-5d949f2008a6)
- **4th (`MKishi`)**: [Discussion Topic](https://community.solafune.com/competitions/26ff758c-7422-4cd1-bfe0-daecfc40db70?menu=discussion&tab=&id=&topicId=86bfc6de-4cfd-40b3-931e-8d676e90f88a)
- **5th (`xie233`)**: [Discussion Topic](https://community.solafune.com/competitions/26ff758c-7422-4cd1-bfe0-daecfc40db70?menu=discussion&tab=&id=&topicId=4b8d0d40-c3d8-4d7b-994e-a5b5ed874955)
