# Meta AI Video Similarity Challenge (VSC22): Copy Detection & Segment Matching Post-Mortem

> **Competition**: [Meta AI Video Similarity Challenge (VSC22)](https://www.drivendata.org/competitions/group/meta-video-similarity/) *(CVPR 2023 Workshop; hosted on DrivenData; completed Dec 2023)*  
> **Platform**: DrivenData / Meta AI (CVPR 2023)  
> **Participation & Prize**: `445` joined overall *(paper counts: `344` participants in Descriptor Track, `212` in Matching Track)* · `$100,000` prize pool  
> **Track**: Video Copy Detection, Metric-Learning Descriptors, Similarity-Matrix 2D Localization & Adversarial Edit Robustness  
> **Dataset**: `~100,000` videos derived from YFCC100M. Training set: **`8,404` query videos** + **`40,311` reference videos** with copied-segment start/end ground truth. Phase 2 test set: **`~8,000` query videos**. References are unedited; queries are mostly **unedited distractors** or contain copied clips subjected to harsh edits (blending, brightness/contrast, blur, rotation, overlays, borders, and **2-scene / 4-scene vertical/horizontal spatial stacking**).  
> **Tracks & Metric**:
> - **Descriptor Track** ([DrivenData #101](https://www.drivendata.org/competitions/101/meta-video-similarity-descriptor/)): Output timestamped frame/video embeddings (`dim ≤ 512`); standardized inner-product search scored by **$\mu$AP** (micro Average Precision).
> - **Matching Track** ([DrivenData #106](https://www.drivendata.org/competitions/106/meta-video-similarity-matching/)): Output `(query_start, query_end, ref_start, ref_end, score)` copied segments; scored by **$\mu$AP**.

---

## 1. Official Final Leaderboard (Phase 1 vs. Phase 2 $\mu$AP)

| Track | Final Rank | Team *(Affiliation)* | Phase 1 $\mu$AP | Phase 2 $\mu$AP | Primary Paper & Code |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **Descriptor** | 🥇 **1st** | **`do something`** *(Tencent WeChat)*\* | `0.9176` | **`0.8717`** | [arXiv:2305.12361](https://arxiv.org/abs/2305.12361) · [GitHub](https://github.com/FeipengMa6/VSC22-Submission) |
| **Descriptor** | 🥈 **2nd** | **`FriendshipFirst`** *(UTS / Baidu / ZJU)* | **`0.9197`** | `0.8514` | [arXiv:2304.10305](https://arxiv.org/abs/2304.10305) · [GitHub](https://github.com/WangWenhao0716/VSC-DescriptorTrack-Submission) |
| **Descriptor** | 🥉 **3rd** | **`cvl-descriptor`** *(LINE / Keio)* | `0.8534` | `0.8362` | [arXiv:2304.11964](https://arxiv.org/abs/2304.11964) · [GitHub](https://github.com/line/Meta-AI-Video-Similarity-Challenge-3rd-Place-Solution) |
| **Descriptor** | **4th** | `Zihao` | `0.7841` | `0.7729` | — |
| **Descriptor** | — | Official Baseline | — | `0.6047` | — |
| **Matching** | 🥇 **1st** | **`do something more`** *(Tencent WeChat)* | **`0.9290`** | **`0.9153`** | [arXiv:2305.15679](https://arxiv.org/abs/2305.15679) · [GitHub](https://github.com/FeipengMa6/VSC22-Submission/tree/main/VSC22-Matching-Track-1st) |
| **Matching** | 🥈 **2nd** | **`CompetitionSecond`** *(UTS / Baidu / ZJU)* | `0.8206` | `0.7711` | [arXiv:2304.10305](https://arxiv.org/abs/2304.10305) · [GitHub](https://github.com/WangWenhao0716/VSC-MatchingTrack-Submission) |
| **Matching** | 🥉 **3rd** | **`cvl-matching`** *(LINE / Keio)* | `0.7727` | `0.7036` | [arXiv:2304.11964](https://arxiv.org/abs/2304.11964) · [GitHub](https://github.com/line/Meta-AI-Video-Similarity-Challenge-3rd-Place-Solution) |
| **Matching** | **4th** | `Zihao` | `0.5687` | — | — |
| **Matching** | — | Official Baseline | — | `0.4411` | — |

*\*Note: Both DrivenData's official winners table and Phase 2 leaderboard rank `do something` 1st on Descriptor (`0.8717`), though the authors' arXiv text also loosely mentions "second prize" / "second place" from Phase 1 (`0.9176` vs. `0.9197`).*

*(Headline takeaway: On Descriptor, #1 beat #2 by **`+0.0203`** $\mu$AP (`0.8717` vs. `0.8514`). On Matching, **#1 blew out #2 by `+0.1442` $\mu$AP (`0.9153` vs. `0.7711`)** by replacing the classical Temporal Network with a 2D-CNN heatmap regressor over the frame-to-frame similarity matrix!)*

---

## 2. Core Winning Breakthroughs

### 2.1 Dual-Level Edit Detection + Scene Splitting (`do something`, #1 Descriptor, `0.8717`)
- **Base encoder**: ViT / SwinV2 image transformers trained with **SSCD** (SimCLR InfoNCE + **KoLeo entropy** regularizer), ensembled across `4` models.
- **Frame Scenes Detection (FSD)**: Classical spatial-border detector splits stacked 2-scene or 4-scene videos into separate clips *before* embedding extraction.
- **Video Editing Detection (VED) + Negative-Bias Score Norm**: Because most query videos are **unedited distractors**, a binary classifier (**CLIP ViT-L-16** frame features → RoBERTa sequence head) detects unedited queries. Critically, simply assigning a small-norm random vector leaves scores clustered near `0`, **colliding with hard positive pairs**! Assigning a small-norm vector **plus an explicit negative bias term** in SSCD background score normalization pushes unedited queries cleanly below all positives.
- **Offline 8:2 single-model ablation**: Base **`0.8580`** → `+ FSD` **`0.9075`** (**`+0.0495`**) → `+ VED` **`0.9492`** (**`+0.0417`**).

### 2.2 Similarity Alignment Model (`do something more`, #1 Matching, `0.9153` — `+0.1442` Margin!)
- **Multi-frame averaged stacking/border removal (`1 fps`)**: Averaging **Canny edge maps** and **pixel standard deviation** across frames suppresses single-frame noise and recursively splits stacked panels / erases static black/colored borders; for split queries, keeps the panel with highest top match similarity.
- **2-Stage Similarity-Matrix Pipeline (model-agnostic!)**:
  1. Compute `(128, 128)` cosine similarity matrices (`>128 s` truncated, `<128 s` zero-padded) using `4` Descriptor models as **data augmentation** (`10k` filtered pairs → `~20k` pairs/round; trained `3 h` on `1× A100`, `bs=64`).
  2. **MobileNet-v3 pre-filter** directly on the `128×128` matrix discards **`95%`** of low-threshold false recalls with zero $\mu$AP loss.
  3. **SAM (`HRNet-w18`, first two conv strides changed to `(1, 1)`)** preserves full `128×128` spatial resolution to regress a **clean diagonal segment heatmap** from the noisy PCA-ensembled descriptor similarity matrix (`2`-fold CV ensemble).
- **RANSAC Slope-Penalized Segment Scoring**: Threshold $t$ → connected components → **RANSAC** linear fit (slope `coef`) → segment confidence:
  $$s = \operatorname{mean}(\text{score}) - \alpha \cdot \operatorname{std}(\text{score}) - \frac{\max(\text{coef}, 1/\text{coef}) - 1}{10}$$
  Ensembled across `3` `(t, α)` operating points: `(0.35, 0.5)`, `(0.1, 1.25)`, `(0.001, 2)`.

### 2.3 Feature-Compatible Progressive Learning (`FriendshipFirst`, #2 Both Tracks)
- Under a fixed **`dim ≤ 512`** embedding cap, naive concatenation of `6` backbones exceeds the dimension budget (and PCA loses accuracy). **FCPL** directly averages heterogeneous backbone features by enforcing **embedding-space compatibility**:
  1. **Stage 1 (ISC21)**: Train frozen anchor `CotNet-50` with **CosFace** ($L_{\text{mtr}}$) on originals + synthetic edits.
  2. **Stage 2 (ISC21)**: Train `6` diverse ImageNet backbones (`ResNet-50`, `ResNeXt-50`, `SKNet-50`, `ViT`, `Swin`, `T2T-ViT`) with $L_{\text{mtr}} + \lambda_r L_{\text{com}}$, where $L_{\text{com}}$ minimizes $L_2$ distance between $L_2$-normalized features of the new model and the frozen anchor → enables **zero-overhead direct vector averaging** across all `6` models!
  3. **Stage 3 (ISC21 + VSC22)**: Convert VSC22 timestamp-aligned copy pairs into image pairs and fine-tune with hard-negative margin $L_{\text{mtr}} + \lambda_r L_{\text{com}} + \lambda_{pn}(L_{\text{pos}} - L_{\text{neg}})$ to bridge the synthetic-to-real edit gap.

### 2.4 Edit-Guided Multi-Crop TTA & Consistency Weighting (`cvl-*`, #3 Both Tracks)
- Started from **ISC-dt1** (ISC21 1st-place contrastive model with large memory bank + negative embedding subtraction) + SSCD score normalization using training references as the noise bank.
- **Edit-guided multi-crop TTA**: A `ConvNeXt` multi-label classifier trained on `AugLy`-simulated edits selects **2 views** (H/V stack), **4 views** (2×2 grid stack), or **5 views** (other edits), stored at **repeated timestamps** inside the descriptor stream; unedited queries are filtered out.
- **Consistency Weighting** *(massive single-line gain!)*: Divide a query's descriptor matrix $X \in \mathbb{R}^{n \times d}$ by its **mean pairwise self-similarity** $\frac{1}{n^2}\sum_{i,j} (XX^\top)_{ij}$. Videos with inserted/copied segments have **lower** internal temporal consistency (boosted), suppressing static/monotonous non-copy false positives!
- **Temporal Concat + PCA**: Sliding-window weighted concatenation `[-2: 0.1, -1: 0.2, 0: 0.4, +1: 0.2, +2: 0.1]` followed by PCA sharpens similarity diagonals.
- **Training-set $\mu$AP ablation (`arXiv:2304.11964` Table 1)**:

| Pipeline Step | Descriptor $\mu$AP | Matching $\mu$AP | $\Delta$ Descriptor |
| :--- | :---: | :---: | :---: |
| Baseline (`ISC-dt1` + score norm + TN) | `0.6817` | `0.5706` | — |
| `+ Edit-guided Multi-crop TTA` | `0.7715` | `0.7367` | **`+0.0898`** |
| `+ Consistency Weighting` | `0.8463` | `0.7525` | **`+0.0748`** |
| `+ Temporal Concat + PCA` | **`0.8692`** | **`0.7594`** | **`+0.0229`** |

---

## 3. Empirical Negative Results & What Failed

| Tested Hypothesis | Observed Outcome | Root Cause |
| :--- | :--- | :--- |
| **Classical Temporal Network (TN) for segment matching** (#2, #3) | Lagged #1 by **`-0.1442` $\mu$AP** (`0.7711` vs. `0.9153`) despite only `-0.0203` gap on Descriptor | Hand-crafted graph-path search cannot clean noisy similarity blocks or exploit global diagonal geometry like a stride-1 2D CNN heatmap regressor. |
| **Similarity Pattern Detection (SPD) & `TransVCL`** (#1 Matching) | SPD failed to optimize; `TransVCL` rejected | SPD struggled with limited segment labels; `TransVCL` consumes raw frame embeddings (coupling the matcher to one descriptor model instead of model-agnostic similarity matrices). |
| **Small-norm random vector *alone* for unedited queries** (#1 Desc) | Collided with hard positive pairs near cosine `0` | Under global $\mu$AP ranking, unedited queries must be pushed *strictly negative* via score-normalization negative bias. |
| **Single-frame Canny edge detection for stacked borders** (#1 Match) | Too noisy to reliably locate split boundaries | Static layout seams persist across time while scene edges move; average Canny + pixel std across all frames (`1 fps`). |
| **Synthetic `AugLy`/auto-augmentation without real pair FT** (#2) | Suboptimal transfer to test queries | Synthetic edits differed visually from real competition query transformations; Stage-3 FT on aligned VSC22 pairs closed the gap. |

---

## 4. Verified Primary Sources
- **Official Challenge & Winners Repo**: [DrivenData Group](https://www.drivendata.org/competitions/group/meta-video-similarity/) · [GitHub (`drivendataorg/video-similarity-challenge`)](https://github.com/drivendataorg/video-similarity-challenge)
- **1st Descriptor (`do something`)**: Wang et al., *A Dual-level Detection Method for Video Copy Detection* ([arXiv:2305.12361](https://arxiv.org/abs/2305.12361)) · [GitHub](https://github.com/FeipengMa6/VSC22-Submission)
- **1st Matching (`do something more`)**: Liu et al., *A Similarity Alignment Model for Video Copy Segment Matching* ([arXiv:2305.15679](https://arxiv.org/abs/2305.15679))
- **2nd Both (`FriendshipFirst` / `CompetitionSecond`)**: Wang et al., *Feature-compatible Progressive Learning for Video Copy Detection* ([arXiv:2304.10305](https://arxiv.org/abs/2304.10305)) · [Desc GitHub](https://github.com/WangWenhao0716/VSC-DescriptorTrack-Submission) · [Match GitHub](https://github.com/WangWenhao0716/VSC-MatchingTrack-Submission)
- **3rd Both (`cvl-descriptor` / `cvl-matching`)**: Yokoo et al., *3rd Place Solution to Meta AI Video Similarity Challenge* ([arXiv:2304.11964](https://arxiv.org/abs/2304.11964)) · [GitHub](https://github.com/line/Meta-AI-Video-Similarity-Challenge-3rd-Place-Solution)
