# ACM RecSys Challenge 2025 (Synerise): Universal Behavioral Profiles Post-Mortem

> **Competition**: [RecSys Challenge 2025 — Universal Behavioral Modeling](https://recsys.synerise.com/) ([Codabench #7230](https://www.codabench.org/competitions/7230/); closed late June 2025; workshop Sept 22, 2025 at ACM RecSys '25, Prague; `416` participating teams)  
> **Platform**: ACM RecSys / Codabench (organized by Synerise)  
> **Track**: Multi-Table Relational Event Logs, Universal User Representation Learning & Embedding Stacking  
> **Submission Contract**: Submit **one fixed-size user embedding matrix** (`embeddings.npy`, `dtype=float16`, `dim ≤ 2048`) paired with aligned `client_ids.npy` (`int64`) for **`1,000,000` relevant clients**. Organizers train fixed server-side MLP probes *separately* for each of **6 downstream tasks** (predicting behavior over the next **14 days**):
> - **3 Open Tasks**: `churn` (binary, active buyers with `≥ 1` purchase; `AUROC`), `propensity_category` (multi-label, top-100 categories), `propensity_sku` (multi-label, top-100 SKUs).
> - **3 Hidden Tasks** *(disclosed only after competition close)*: `hidden1` (conversion — will user make a purchase?), `hidden2` (**new product propensity** — popular items appearing in the eval period that were **unseen during training**!), `hidden3` (price-bucket propensity).
> **Evaluation Metric**: `AUROC` for binary/hidden tasks; **`0.8 · AUROC + 0.1 · Novelty + 0.1 · Diversity`** for category and SKU propensity. Overall ranking by **Borda count** ($\sum_{\text{task}} (N - k)$ across all 6 tasks).

---

## 1. Official Final Leaderboard (`arXiv:2508.07748` Table 2)

| Rank | Team (Affiliation) | Churn | Category | SKU | Hidden 1 *(Conv.)* | Hidden 2 *(New SKU)* | Hidden 3 *(Price)* | Sum | Borda | Primary Sources |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 🥇 **1st** | **`rec2`** *(Recruit & Indeed, JP)* | `0.7375` | `0.8179` | **`0.8224`** | **`0.7717`** | **`0.8293`** | **`0.8161`** | **`4.7949`** | **`662`** | [GitHub (`yukia18`)](https://github.com/yukia18/recsys-challenge-2025-1st-place) |
| 🥈 **2nd** | **`ai_lab_recsys`** *(Sber AI Lab / HSE / MSU; 1st Academic)* | `0.7376` | **`0.8180`** | `0.8130` | `0.7649` | `0.8052` | `0.8117` | `4.7504` | `653` | [arXiv:2508.07748](https://arxiv.org/abs/2508.07748) · [GitHub (`antklen`)](https://github.com/antklen/recsys_challenge_2025) |
| 🥉 **3rd** | **`SenseLab`** *(NTT DOCOMO R&D, JP)* | `0.7374` | **`0.8180`** | `0.8081` | `0.7637` | `0.8081` | `0.8116` | `4.7469` | `647` | [GitHub (`NTT-DOCOMO-RD`)](https://github.com/NTT-DOCOMO-RD/recsyschallenge2025-solution-senselab) |
| **4th** | **`ambitious`** *(Yandex)* | **`0.7389`** | `0.8151` | `0.8041` | `0.7699` | `0.7948` | `0.8147` | `4.7375` | `641` | [arXiv:2508.06970](https://arxiv.org/abs/2508.06970) |
| **5th** | `embednbreakfast` | `0.7366` | `0.8162` | `0.8134` | `0.7575` | `0.8039` | `0.8067` | `4.7343` | `638` | — |

*(Notice where `rec2` won the entire competition: **`hidden2` (`0.8293` vs. `0.8052 / 0.8081 / 0.7948`, `+0.021` to `+0.035`!)** and `SKU` (`0.8224` vs. `0.8130`)! Because `hidden2` tested **unseen products**, solutions that over-specialized embeddings to the 100 known open-task SKUs lagged badly on unseen generalization.)*

---

## 2. Dataset Schema & Multi-Table Forensics

Five asynchronous event tables plus `product_properties` (joined on `sku`), with `price` quantized into `100` quantile buckets and anonymized text (`name`, `query`) quantized as **16 discrete LLM embedding codes** in `{0, …, 255}`:

| Event Table | Total Interactions *(Table 1, `arXiv:2508.07748`)* | Unique Clients | Unique Entities | Avg. Length | Key Fields |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `page_visit` | `156,032,014` | `18,435,078` | `12,650,786` URLs | `8.46` | `client_id, timestamp, url` |
| `search_query` | `10,218,831` | `1,288,493` | — | `7.93` | `client_id, timestamp, query[16]` |
| `add_to_cart` | `5,674,064` | `1,887,989` | `1,178,412` SKUs | `3.00` | `client_id, timestamp, sku` |
| `remove_from_cart` | `1,937,170` | `552,932` | `650,078` SKUs | `3.50` | `client_id, timestamp, sku` |
| `product_buy` | `1,775,394` | `744,980` | `519,606` SKUs | `2.38` | `client_id, timestamp, sku` |

- **Distribution shift between `18.4M` all users and `1.0M` relevant users**: The `1M` scored `relevant_clients` have **far longer** page-visit and search-query histories than the full user pool. `ai_lab_recsys` reported that training `GRU-AE` on all `18.4M` users did **not** beat training strictly on the `1M` relevant-client distribution!
- **Temporal validation split**: Official `split_data.py` reserves the final `28` days (`14` days downstream MLP train target + `14` days downstream MLP val target) and computes user embeddings strictly from earlier events. For final submission, regenerate embeddings on **100% of provided events** up to the cutoff.

---

## 3. Core Winning Breakthroughs Across Top 4

### 3.1 `rec2` (#1, `662` Borda): Supervised Contrastive + MTL Transformers → Multi-Task Inverted-Bottleneck Stacking
- **3 orthogonal embedding streams**:
  1. `cl_transformer`: **Supervised Contrastive Learning Transformer** (plus auxiliary `relevant_clients` probability features).
  2. `mtl_transformer`: **Multi-Task Learning Transformer** over chronological event logs.
  3. `feature_engineering`: Rich multi-window statistical aggregations extending the official baseline.
- **Embedding compression via 6-task Inverted-Bottleneck ResMLP (`stacking/torch/model.py`)**: Concatenates the 3 streams, projects into a **`512`-dim `GELU` bottleneck** (the submitted embedding!), and passes through `3` pre-LayerNorm inverted-bottleneck residual blocks (`2048 → 4096 → 2048`, `lr=1e-3`, `bs=1024`, `15` epochs).
- **Crucial generalization trick — 3 auxiliary cart proxy tasks**: In addition to the 3 open targets (`churn`, `propensity_sku`, `propensity_category`), `rec2` trained `3` extra dense-signal heads (**`churn_cart`, `cart_sku`, `cart_category`**). Because add-to-cart events are **`3.2×` denser** than purchases (`5.67M` vs. `1.78M`), jointly predicting cart + purchase kept the 512-d bottleneck rich for unseen hidden tasks (`hidden2 = 0.8293`, #1 by `+0.0212`!). *(Note: their repo includes `PCA + orthogonal_procrustes` alignment and SVD options, both left **disabled** in final `stacking.yaml`.)*

### 3.2 `ai_lab_recsys` (#2, `653` Borda, 1st Academic; `arXiv:2508.07748`): Full-Sequence GRU Autoencoding & Per-Source Normalization
- **Core insight**: Next-event Transformers focus on short-term last-step intent, whereas **reconstructing the entire chronological sequence (`len ≤ 128`) from a single bottleneck vector** forces the embedding to retain global, task-agnostic behavioral information (including for unseen hidden tasks!).
- **GRU-AE architecture**: Merge all 5 event types into one time-sorted sequence; represent each event as the **sum** of categorical field embeddings (`day` or `week` index, `event_type`, `category`, `price[100]`, top-`5,000` `SKU`/`URL` + shared `rare` + explicit `missing` token, plus `<SOS>`/`<EOS>`). Take the final-step hidden state of a 3-layer `512`-d GRU (`dropout=0.1`) as the user embedding, **add it to every decoder step's input**, and predict each field with separate CE heads under teacher forcing.
- **Single-model surprise — `GRU-AE day_event_type` vs. `week_all` (Final LB Table 2)**:
  - `GRU-AE week_all` (all fields + week index): best overall single model (`Sum = 4.6304`), beating `Next URL` (`4.4279`), `Next product` (`4.3073`), `iALS page visits` (`4.2938`), and `iALS categories` (`4.1862`)!
  - **`GRU-AE day_event_type`** (tiny 2-layer `128`-d GRU, `dropout=0.5`, **only day index + event type, zero item IDs!**): `Sum = 4.5985`, yet scored **`0.7908` on `hidden2`** vs. **`0.7476`** for `week_all` (**`+0.0432`**!) — because without SKU IDs it could not overfit old SKUs!
- **Cross-paradigm concatenation (`1,066` dims total) & normalization rule**:
  - Combined `4× GRU-AE` (`week_all`, `all`, `day_event_type`, `sku_text` over `4×16=64` quantized name tokens), **`SmolLM2-135M`** embeddings of **plain-text serialized event logs** (last `64` interactions → 2nd best single model on local val `2.2977`!; last `90` search queries), `2× GPT-2` next-event Transformers (`Next URL`, `Next product`), `2× iALS` (buy=`3`, cart=`1` on categories; visits on URLs), `LightFM` (buy=`1`, cart=`0.7`, **remove=`-0.5`** + text embeddings), and multi-window handcrafted features.
  - **Normalization & imputation before concatenating for a downstream MLP**: PCA-compress large streams (`128` for `SmolLM2-all`, `64` for `SmolLM2-search` & `512`-d `GRU-AE`s) → **unit $L_2$-normalize every *model-generated* user vector separately** → apply **`QuantileTransformer` (uniform)** to *handcrafted numeric features* → fill missing values with **mean imputation (beat zero imputation!)**. Local val jumped `2.3953` (best single) → **`2.4257`**.

### 3.3 `SenseLab` (#3, `647` Borda) & `ambitious` (#4, `641` Borda; `arXiv:2508.06970`)
- **`SenseLab` (#3)**: Combined relational **GNN embeddings** (`RGCN-MTL`, `RGCN-TSE`, `RGAT`) with handcrafted multi-table behavioral features.
- **`ambitious` (#4 — cleanest ablations!)**:
  1. **20-layer `252M` Heterogeneous Causal Transformer (`hidden=1024, N=256`)** splitting each event into **content** (`price`, shared `EmbeddingBag` over `16` quantized text bins, **Multi-size Unified Embedding** table `524,288` with `2` hash lookups per high-cardinality ID) + **context** (`event_type`, `pos`, `dow`, `hour`, `log(1 + hours_since_last)`, `log(1 + days_since_first)`). Trained with **4 joint objectives**: `NETP` (next event type CE) + `TDP` (`log(1+Δh)` MSE) + `NIP` (**improved `logQ`-corrected sampled softmax** with uncertainty weight $w_{up} = \operatorname{sg}(1 - P(p|u))$, `8,192` in-batch + `8,192` uniform negatives) + `NUP` (in-batch cosine softmax).
     - *Scaling ablation (Table 3)*: `3M → 19M → 126M → 252M` params steadily improved Churn (`0.7329 → 0.7404`) and Category (`0.7957 → 0.8048`).
     - *Objective ablation (Table 2)*: Removing `NIP` hurt Category (`0.8048 → 0.7974`) and SKU (`0.7735 → 0.7695`) most; removing `TDP` hurt Churn (`0.7404 → 0.7369`).
  2. **`TwHIN` Multi-Edge Bipartite Graph (`1.5M` users, `d=256`, `dropout=0.3` before L2 norm)**: Adding `add_to_cart` edges (`P&A`) crushed purchase-only (`P`): Churn **`0.6083 → 0.6625`**, Category **`0.6719 → 0.7048`**, SKU **`0.6321 → 0.6719`**. Initializing `TwHIN`'s item encoder from the pretrained Transformer further lifted SKU **`0.6719 → 0.6815`**. *(Increasing `d` from `256 → 512` gave no gain.)*
  3. **Piecewise-Linear-Encoded `DCN-v2` + Contrastive Loss (`30%` event masking)**: Fused `346` handcrafted features (`205` across `7/14/28/60/all`-day windows + `141` topical `k-means(5/10)` item-name cluster & `7` price-segment aggregates under **exponential decay** $w = \exp(-\Delta t / (\tau \cdot 86400))$, $\tau \in \{28, 50, 100\}$ days) encoded via `64`-quantile × `32`-sub-interval piecewise-linear bins, plus `3`-layer `DCN-v2` (`r = 64, 32, 32`) → `4`-layer DenseNet. Adding **contrastive loss (`30%` random event masking, `8,192` in-batch negatives)** alongside open-task BCE jumped Category **`0.7972 → 0.8115` (`+0.0143`)** and SKU **`0.7862 → 0.7952` (`+0.0090`)**!

---

## 4. Empirical Negative Results & What Failed

| Tested Hypothesis | Observed Outcome | Root Cause |
| :--- | :--- | :--- |
| **Training `GRU-AE` on all `18.4M` users vs. `1.0M` relevant users** (`ai_lab_recsys`) | No gain over training on `1.0M` relevant users | Relevant users have much longer visit/search sequences; the `17.4M` sparse users diluted sequence distribution. |
| **Relying solely on SKU-heavy models for unseen-item `hidden2`** (`ai_lab_recsys`, `ambitious`) | `GRU-AE week_all` lagged (`0.7476`) vs. ID-free `day_event_type` (`0.7908`); `ambitious` scored #1 Churn (`0.7389`) yet #4 overall (`hidden2 = 0.7948`) | High-cardinality item-ID embeddings overfit seen SKUs; activity-cadence, price-segment, text-cluster, and cart-proxy representations transfer to new products. |
| **Zero imputation & unnormalized embedding concat** (`ai_lab_recsys`) | Worse downstream MLP performance than mean imputation + per-stream scaling | Fixed downstream MLPs are sensitive to mismatched feature scales across heterogeneous encoders; use per-user L2 norm (model embeddings) + `QuantileTransformer` (handcrafted) + mean fill. |
| **`TwHIN` `d=512` vs. `256`** (`ambitious`) | No improvement | Overfit sparse bipartite graph; `d=256` + `0.3` pre-norm dropout was optimal. |
| **Purchase-only graph (`P`) vs. purchase + cart (`P&A`)** (`ambitious`) | `-0.054` Churn, `-0.033` Category, `-0.040` SKU | Purchase edges (`1.78M`) are far too sparse; adding cart edges (`5.67M`) dramatically densifies the graph. |

---

## 5. Verified Primary Sources
- **Official Site & Repo**: [recsys.synerise.com](https://recsys.synerise.com/) · [GitHub (`Synerise/recsys2025`)](https://github.com/Synerise/recsys2025) · [Codabench #7230](https://www.codabench.org/competitions/7230/)
- **1st Place (`rec2`)**: [GitHub (`yukia18/recsys-challenge-2025-1st-place`)](https://github.com/yukia18/recsys-challenge-2025-1st-place)
- **2nd Place (`ai_lab_recsys`)**: Klenitskiy et al., *Encode Me If You Can: Learning Universal User Representations via Event Sequence Autoencoding* ([arXiv:2508.07748](https://arxiv.org/abs/2508.07748)) · [GitHub (`antklen/recsys_challenge_2025`)](https://github.com/antklen/recsys_challenge_2025)
- **3rd Place (`SenseLab`)**: [GitHub (`NTT-DOCOMO-RD/recsyschallenge2025-solution-senselab`)](https://github.com/NTT-DOCOMO-RD/recsyschallenge2025-solution-senselab)
- **4th Place (`ambitious`)**: Makeev et al., *Blending Sequential Embeddings, Graphs, and Engineered Features* ([arXiv:2508.06970](https://arxiv.org/abs/2508.06970))
