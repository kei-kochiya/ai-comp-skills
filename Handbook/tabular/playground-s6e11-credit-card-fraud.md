# Playground Series S6E11: Predicting Credit Card Fraud — Top Solutions & Post-Mortem

> **Competition**: [Kaggle Playground Series Season 6 Episode 11](https://www.kaggle.com/competitions/playground-series-s6e11) *(Nov 1 – Dec 1, 2026; final deadline Nov 30, 2026 UTC; included per explicit user request as a companion to S6E1–S6E10 despite sparse writeups and `< 1` month since close)*  
> **Platform**: Kaggle *(Synthetic Tabular Playground; `3` Swag prizes, no medals/points)*  
> **Participation**: **`3,768` teams** (`6,635` entrants, `3,954` participants, `48,466` submissions)  
> **Target & Metric**: Binary `is_fraud` (`1.67%` train fraud rate) · **Area Under the ROC Curve ($\text{ROC-AUC}$)** ↑  
> **Dataset**: `train.csv` **`699,960` rows** (`98.53 MB`, `24` features per 2nd-place writeup) · `test.csv` `~300k` rows (`41.07 MB`, `~60k` Public / `~240k` Private, `~20% / ~80%` split; `sample_submission.csv` starts at `id=699960`) · **Original Seed**: [`Credit Card Fraud Detection 2026`](https://www.kaggle.com/datasets/uditjain13/credit-card-fraud-detection-2026) (`20,000` transactions, `339` frauds = `1.70%`).

---

## 1. Official Top-10 Private Leaderboard & Severe Shakeup

S6E11 produced one of the sharpest shakeups in Season 6 because blind blending of public notebooks chased the noisy `~20%` Public split (`~1,000` positive frauds). Public #1 (`Jason Seol`, `0.98888`) dropped to **#1,905** on Private; largest climb was **`+1,048`**, largest drop **`−3,396`**. Community analysis ([discussion #765300](https://www.kaggle.com/competitions/playground-series-s6e11/discussion/765300)) documented a sharp cliff at **`0.954` Public AUC**: **`277/280` (`99%`)** submissions in `0.953–0.954` stayed inside Private Top 1,000 vs. only **`234/593` (`39%`)** above `0.954`.

| Private Rank | Team | Private AUC ↑ | Public AUC | Shakeup | Public Rank | Entries | Writeup |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 🥇 **1st** | `Millky` | **`0.95019`** | *not stated* | **`+848`** | `#849` | 23 | *(none published)* |
| 🥈 **2nd** | **`Altan Sener`** | **`0.95006`** | `0.95383` *(D1 `0.95374`)* | **`+569`** | `#571` | 106 | [2nd Place](https://www.kaggle.com/competitions/playground-series-s6e11/writeups/2nd-place-solution) |
| 🥉 **3rd** | `Prior` | **`0.95006`** | `0.95964` | `+14` | `#17` | 55 | *(none published)* |
| **4th** | **`Ole-Jakob`** | `0.94989` | *not stated* *(LR ctrl `0.95284`)* | **`+750`** | `#754` | 23 | [4th Place](https://www.kaggle.com/competitions/playground-series-s6e11/writeups/4th-place-solution-writeup) |
| **5th** | `Ian Tomb` | `0.94982` | *not stated* | **`+825`** | `#830` | 11 | *(none published)* |
| **6th** | **`merchandise hunter`** *(V. Shen)* | `0.94981` | *not stated* | **`+277`** | `#283` | 105 | [6th Place](https://www.kaggle.com/competitions/playground-series-s6e11/writeups/6th-place-hunt-for-the-merch-is-not-over) |
| **7th** | **`MILANFX`** *(Xin Feng)* | `0.94980` | `0.95312` | **`+727`** | `#734` | 3 | [7th Place](https://www.kaggle.com/competitions/playground-series-s6e11/writeups/7th-place-solution-a-simple-logreg-blender) |
| **8th** | `Yan` | `0.94979` | *not stated* | **`+807`** | `#815` | 7 | *(none published)* |
| **9th** | `tan luu` | `0.94975` | *not stated* | **`+707`** | `#716` | 11 | *(none published)* |
| **10th** | **`It Works`** *(Oppenheimer)* | `0.94975` | `0.95326` | **`+764`** | `#774` | 4 | [10th Place](https://www.kaggle.com/competitions/playground-series-s6e11/writeups/10th-place-one-small-trick-that-held-up-on-privat) |

*(Note: Kaggle's `/writeups` index tab returned 404; only the `5` Top-20 writeups above were published via Leaderboard/Discussion links, plus #21 and #173 below.)*

---

## 2. Dataset Forensics & Synthetic-Generator Regime

- **Reverse-engineered original seed (#7)**: The `20k` seed dataset came from a synthetic `np.random.default_rng(2026)` logistic formula with theoretical ceiling **`0.948` AUC** (~`80/339` frauds had `< 5%` true probability). Kaggle's synthetic rows carry GPT-2/GReaT-style (`temp ~ 0.7`) text-generator fingerprints (repeating exact values, digits, decimals, and BPE pieces) layered on top of a **mostly additive** signal — explaining why **GLM-offset shallow trees (`2–4` leaves)**, **target-first/anywhere GPT-2**, and **exact-value/digit-prefix TEs** broke past `0.950+`.
- **Zero-fraud zone (`merchant_risk_score`)**: `merchant_risk_score < 12.8` contained **`11,613` train rows with `0` frauds** (`4,980` test rows). Pushing those rows to the bottom of the ranking helped #2 marginally (`0.95003 → 0.95006`), was neutral/omitted by #4 (`< 13.1`), and **slightly hurt** #7 (`0.94964 → 0.94962`); wider zones hurt across the board.

---

## 3. All Published Top-20 Writeups & Key Breakthroughs

1. **#2 — Altan Sener (`0.95006` Priv; `0.953269` CV / `0.95383` Pub)**:
   - **Pre-registered promotion gate** on shared `StratifiedKFold(5, seed=42)`: accept only if `>= +1e-5` over a near-copy control, better on `>= 4/5` folds, `95%` bootstrap CI `> 0`, and holds inside a second independent stack.
   - **274 base models** (`139` own + `135` public OOFs) + `40` group-average summaries (`~2,500` GBDTs): GLM + boosting (`0.9513` CV, strongest solo), GPT-2 row-as-sentence LMs (`0.9508` CV), GBDTs (`~0.9503` with strict in-fold exact-value/digit TEs at smoothing `5, 20, 50, 200`), RealMLP/TabM/EBM/TabPFN-3.5+GLM (`0.944–0.9509`), and a **self-supervised masked-value transformer** pretrained on unlabeled `train + test` (`0.9494` solo, yet **`+7e-5` to the stack** — biggest single marginal gain!).
   - **Blender**: `65%` group-penalized regularized LR on ranks + `35%` **LAPS** (`16`-seed pairwise bootstrap forward selection, stopping at `40` models) + conservative `merchant_risk_score < 12.8` bottom-push (`D1 0.95003 → D1P 0.95006`).
2. **#4 — Ole-Jakob (`0.94989` Priv)**:
   - **Difficulty-balanced 6-fold CV**: Assigned per-row AUC error difficulty from an initial throwaway XGB + RealMLP, then dealt rows by `(class, difficulty)` across `6` folds — shrinking fold AUC spread **`0.0024 → 0.0006`**.
   - **59 own L1 models** (61 coding-agent runs): XGBoost on LR `init_score` with nested digit/decimal/BPE-piece TEs, positive-rich-context TabPFN, label-first `distilgpt2` (`log P(row|fraud) − log P(row|not fraud)`), and **`14` partial-signal columns** (`8` residual tables + `6` GPT-2 readouts; e.g., `nb_inter_pairs6` had `|r| <= 0.30` with all full models yet took the **3rd-largest stack weight**!).
   - **Blender**: Plain LR on all `59` logits (already #4 solo!) blended `70/30` with `@amanatar`'s stack (`+4e-5` Priv, `+46e-5` Pub noise).
3. **#6 — `merchandise hunter` / Vyacheslav Shen (`0.94981` Priv)**:
   - Strict gate (`>= 4/5` folds, mean gain `> 2·SE`, shuffled-label & held-out-block leak tests). `~190` L1 models + `4`-seed **"Storyteller" GPT-2** + `24`-epoch TPU **"Detective" GPT-2** (target placed anywhere in field order: **`+5.7e-5` across `5/5` folds**). `L2` LogReg (`C=0.1`) on within-fold rank-logits (`5` repeats), `50/50` blended with `goodpjw2008`'s wide LM stack (label-free test-side position trend removed) + `< 13.1` bottom-push.
4. **#7 — `MILANFX` / Xin Feng (`0.94980` Priv, only `3` entries!)**:
   - **Clean `All-Models LR` vs. `Hill Climbing` ablation**:
     - `All Models (412)` via single `L2` LogReg (`C=0.01`) on `logit((rank − 0.5)/n)`: `0.952925` OOF / `0.95312` Pub / **`0.94980` Priv**
     - `Hill Climber (111)`: `0.953269*` OOF / `0.95331` Pub / `0.94964` Priv *(overfit OOF; notes Hill Climbing beat All-Models LR in only `1/9` Playground episodes!)*
     - `Hill Climber (111) + Zones`: `0.953313*` OOF / `0.95335` Pub / `0.94962` Priv
   - **Rare-family additions (`47` own + `365` filtered public OOFs)**: `15` `Q-FT` transformers (`0.9494–0.9508`), `12` target-first GPT-2 (`0.9453–0.9504`, `~9u` of `12u` author-contribution drop in LOAO), `12` TFMs (`TabPFN-3.5`, `Kumo`, `Seldon`, `InPriorA`, `TabDPT` `0.9473–0.9511`) unlocked under `1.67%` imbalance via **all positives + `1/10` negatives × `10` bags** (`1.67% → 14.5%` context fraud rate!), `6` `AO-ARM`, `2` Replica scores. Used Ridge reconstruction check on OOF vs. test logits to catch mismatched files.
5. **#10 — `It Works` / Oppenheimer (`0.94975` Priv, only `4` entries!)**:
   - **Hard-row focused `L2` LogReg stacker (`C=0.005`)**: On `~200` logit-rank models, fitted the stacker **only on hard rows** (`~zone & (top10_mean_logit_rank > 60th pct)` ≈ `40%` of rows capturing **`97.8%` of all frauds**), then scored all rows: `0.95246 → 0.95259` Nested CV, `0.95272 → 0.95326` Pub, **`0.94961 → 0.94975` Priv** (`+14u`!).
6. **Notable Outside Top 20**:
   - **#21 (`Mouad Leachouri`)**: Digit-prefix & suffix TE keys lifted XGBoost `0.94887 → 0.95019`; GLM-init `4`-leaf LightGBM reached `0.95052` solo.
   - **`RealReem` (#173 official `0.94946`; unselected `0.94968` ≈ #17–18)**: Only `26` own models (`0` public OOFs); reverse column serialization in `Qwen2.5-0.5B` (`+0.00100` solo vs. forward) + GPT-2 target-first (`+0.00060`) + cross-family distillation (`Qwen_KD`) had the smallest Pub→Priv drop (`−0.00159`).

---

## 4. Empirical Negative Results & What Failed

| Tested Hypothesis | Observed Outcome | Root Cause |
| :--- | :--- | :--- |
| **Chaining LB-tuned public blends** (#2, LB analysis) | Cautionary stack: `0.95260` CV / `0.95425` Pub → **`0.94859` Priv**; Public #1 → `#1,905` | Chasing noise in `~1,000` Public-split frauds catastrophically overfit the `20%` Public slice. |
| **Hill Climbing / sequential forward selection vs. all-member `L2` LR** (#4, #7, #10) | #7: `0.94964` vs. `0.94980` Priv; #4: `0.94955–0.94968` vs. `0.94975–0.94985`; #10 pruning to top `40/100` hurt | Greedy selection overfits OOF on correlated high-AUC pools and drops weak orthogonal models. |
| **Appending original `20k` seed rows directly** (#2) | **`−0.0006` to `−0.0011`** AUC | Synthetic generator's GPT-2 label/feature distribution differs from the raw seed. |
| **AutoFE (`OpenFE`/`featuretools`), standalone TFMs, GNNs, kNN, FM, encoder CLS heads** (#2, #6) | Zero-shot LLM `0.79`; AutoFE lost on LB; standalone TFMs/ModernBERT/DeBERTa-v3/GPT-2-emb→trees failed | `1.67%` imbalance starved default TFM contexts (fixed by all-pos + `1/10`-neg bagging in #7); signal is generative/additive. |
| **Stacker distillation, `LightGBM` stacker, wider zero-fraud zones, soft hard-row weights** (#2, #6, #7, #10) | Distillation leaked; `LGBM` stacker `0.95167` vs. `0.95246` LR; wider zones hurt | High-variance non-linear stackers and brittle hard rules overfit rare-positive tails. |

---

## 5. Verified Primary Sources
- [Competition Overview](https://www.kaggle.com/competitions/playground-series-s6e11/overview) · [Leaderboard](https://www.kaggle.com/competitions/playground-series-s6e11/leaderboard) · [Original Dataset](https://www.kaggle.com/datasets/uditjain13/credit-card-fraud-detection-2026) · [Shakeup Thread #763591](https://www.kaggle.com/competitions/playground-series-s6e11/discussion/763591) · [`0.954` Cliff Analysis #765300](https://www.kaggle.com/competitions/playground-series-s6e11/discussion/765300)
- [2nd (`Altan Sener`)](https://www.kaggle.com/competitions/playground-series-s6e11/writeups/2nd-place-solution) · [4th (`Ole-Jakob`)](https://www.kaggle.com/competitions/playground-series-s6e11/writeups/4th-place-solution-writeup) · [6th (`merchandise hunter`)](https://www.kaggle.com/competitions/playground-series-s6e11/writeups/6th-place-hunt-for-the-merch-is-not-over) · [7th (`MILANFX`)](https://www.kaggle.com/competitions/playground-series-s6e11/writeups/7th-place-solution-a-simple-logreg-blender) · [10th (`It Works`)](https://www.kaggle.com/competitions/playground-series-s6e11/writeups/10th-place-one-small-trick-that-held-up-on-privat)
- [21st (`Mouad Leachouri`)](https://www.kaggle.com/competitions/playground-series-s6e11/writeups/21st-place-digit-prefix-target-encoding-glm-boos) · [`RealReem` Solo 26-Model Analysis #763874](https://www.kaggle.com/competitions/playground-series-s6e11/discussion/763874)
