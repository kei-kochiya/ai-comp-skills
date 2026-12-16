# NeurIPS 2024 — Predict New Medicines with BELKA: DEL OOD Molecular Binding Post-Mortem

> **Competition**: [NeurIPS 2024 — Predict New Medicines with BELKA](https://www.kaggle.com/competitions/leash-BELKA) *(Kaggle Featured; Apr 4 – Jul 9, 2024)*  
> **Platform**: Kaggle  
> **Participation & Prize**: **`1,950` teams** (`9,077` entrants, `2,364` participants, `37,425` submissions) · **`$50,000`** (`$12k / $10k / $10k / $8k / $5k` + `$5k` Top Student Group)  
> **Track**: Ultra-Scale Molecular Chemistry (`~295M` rows, `~0.5%` positive), Extreme OOD Building-Block & Scaffold Generalization (`+850` to `+1,023` Shakeup!), Topological Self-Supervised Pretraining & Sub-Epoch Early Stopping  
> **Dataset & Splits**: DNA-Encoded Library (**DEL**) screen across `133M` molecules and **`3` protein targets** (`BRD4`, `HSA`, `sEH`/`EPHX2`): **`~98M` train rows/protein** (`~295M–300M` total, `~0.5%` hit rate), `200K` val/protein, `360K` test molecules/protein (`~35%` Public / `~65%` Private). Test contained: (1) shared/random + Murcko scaffold splits, (2) **reserved unseen OOD building blocks (BBs)**, and (3) a **private-test-only proprietary non-triazine library (`AMA014`)**.  
> **Evaluation Metric**: Updated mid-competition ([#503232](https://www.kaggle.com/competitions/leash-BELKA/discussion/503232)) from micro AP to **Average Precision computed individually per `(protein, split group)` pair, then averaged across groups** ↑.

---

## 1. Official Final Top-5 & Key Published Gold Writeups (Massive Shakeup!)

*(Public LB #1 `DDMU` `0.53544`, #2 `looseRs` `0.52913`, #3 `alan chen` `0.52069` all dropped massively once the non-triazine `AMA014` private split was scored!)*

| Private Rank | Team / Winner | Public AP | Private AP ↑ | Shakeup | Core OOD Strategy | Primary Source |
| :---: | :--- | :---: | :---: | :---: | :--- | :--- |
| 🥇 **1st** | **`Victor Shlepov`** | *not stated* | **`0.30619`** | **`+850`** | Tiny **4L Transformer (`d=32`, 43-tok char)** + `MLM` + **SMILES→ECFP (`2048`-bit) distillation** + `BinaryFocalLoss` | [Writeup](https://www.kaggle.com/competitions/leash-BELKA/writeups/victor-shlepov-1st-place-solution-updated) |
| 🥈 **2nd** | `Smeet159` | *not stated* | `0.30259` | **`+1,020`** | *(No writeup published; `2` entries)* | — |
| 🥉 **3rd** | `Mohib` | *not stated* | `0.29028` | **`+1,023`** | *(No writeup published; `9` entries)* | — |
| **4th** | `Takako` | *not stated* | `0.28772` | **`+1,004`** | *(No writeup published; `10` entries)* | — |
| **5th** | **`hengck23`** | `0.46607` *(#42)* | `0.28557` | **`+37`** | Char tok + 1D-CNN stem → **`1D-CNN + Transformer + Mamba`** (`BN eps=5e-3, mom=0.2`) | [Writeup](https://www.kaggle.com/competitions/leash-BELKA/writeups/mamba1-one-fold-lb0-432-5th-solution-ensemble-of-c) |
| **8th** | **`Vlad Vinogradov`** | *not stated* | `0.28059` | **`+451`** | Split **Shared (memorize) vs. Non-Shared (`HIBB` Tanimoto `0.7/0.4` CV + early stop)**; `MolFormer 45M` + `RoBERTa 8M` | [Writeup](https://www.kaggle.com/competitions/leash-BELKA/writeups/vlad-vinogradov-8th-place-private-solution-a-singl) |
| **11th** | **`Đăng Nguyễn Hồng`** | `0.448` | `0.27853` | **`+134`** | Joint **`MLM + MTR` (`189` RDKit)** on train+upsampled test (`RoBERTa` solo **`0.301` Priv!**) | [Writeup](https://www.kaggle.com/competitions/leash-BELKA/writeups/ng-11th-place-solution-ssl-pretraining-multi-model) |
| **13th** | **`looseRs`** *(#2 Pub)* | `0.52913` | `0.27789` | `−11` | Shared CNN/BiGRU/GBDT + Non-shared **`ChemBERTa-77M-MTR` rank-avg** + BB-split XGB | [Writeup](https://www.kaggle.com/competitions/leash-BELKA/writeups/loosers-2nd-public-13th-private-solution) |
| **14th** | **`GORNA`** *(#7 Pub)* | `0.50735` | `0.27729` | `−7` | `ChemBERTa-77M-MTR` validated **every `0.01` epoch inside Epoch 1** (`19` ckpts) | [Writeup](https://www.kaggle.com/competitions/leash-BELKA/writeups/gorna-14th-place-solution-7th-in-public-all-we-nee) |

---

## 2. Core Winning Breakthroughs

### 2.1 Tiny Bottlenecked Transformer + SMILES-to-ECFP Topological SSL (`Victor Shlepov`, #1, `+850`!)
- **Extreme capacity bottleneck prevents BB memorization**: Every standard big model memorized the combinatorial DEL building blocks instead of learning chemistry! `#1` used a **flat `4`-layer Transformer encoder (`d_model = 32`, `8` heads, `43`-token vocab** from accidental character-level splitting where atoms, digits, and bracketed tokens like `[C@@]` are separate tokens).
- **2-stage transductive SSL pretraining (zero label overfitting!)**:
  1. **MLM** (`15%` masked: `80/10/10`) on combined **train + test + external sEH DEL** (`~100` ep × `10k` steps, `bs=2,028`).
  2. **SMILES → ECFP fingerprint pretraining**: Locked embeddings, predicted **`2,048`-bit ECFP (`include_chirality=True`)** with a sigmoid head (`~20–50` ep, `~0.4` MAP) — forcing the tiny `d=32` encoder to encode true 2D topological/chiral substructure!
  3. Fine-tuned on the `3` targets with **masked `BinaryFocalLoss`**, validated by holding out `3%` of BBs (`~9M` non-shared rows).
- **Independent validation (`#11`, `Đăng Nguyễn Hồng`)**: Joint **`MLM + MTR` (Multi-Task Regression over `189` min-max normalized RDKit descriptors)** on train + **upsampled test SMILES** with SMILES enumeration produced a single `RoBERTa (char-tok)` scoring **`0.301` Private** (`0.399` Public) and `Squeezeformer (MTR)` scoring **`0.290` Private**!

### 2.2 Split Shared-vs.-OOD Pipelines, `HIBB` CV & Sub-Epoch Early Stopping (`#5`, `#8`, `#13`, `#14`)
- **Why random CV is completely useless**: `#11` proved a **BB-ID-only MLP** achieved **`65.5` AP** on shared BBs *without ever seeing a molecule*! Meanwhile, single BB-held-out folds had massive seed variance (`13.5` vs. `32.4`).
- **Separate ID & OOD pipelines (`#8`, `#13`, `#14`)**:
  - **Shared BBs**: Train on all `98M` rows, take the **last checkpoint** (intentionally memorizing combinatorial BB interactions; `1D-CNN + ECFP` hit `0.66001` CV in `#14`).
  - **Non-Shared / OOD BBs**: `#8` built **HIBB** splits via Lo-Hi Balanced Vertex Minimum `k`-Cut (Tanimoto cutoff **`0.7`** for `BB1`, **`0.4`** for merged `BB2+BB3`) + rolling `5`-fold BB-exclusive splits (`50/50` pos/neg train, `~1.5%` pos val) + **`50%` SMILES re-enumeration**; `#13` used **rank-averaging** across `ChemBERTa-77M-MTR` models.
  - **Sub-epoch early stopping (`#14`, `GORNA`)**: Large pretrained `ChemBERTa-77M-MTR` overfit non-shared BBs in **`< 1` epoch** — validating **every `0.01` epoch** across `19` checkpoints inside Epoch 1 was required to catch the OOD peak!
- **Extreme-imbalance BatchNorm fix (`#5`, `hengck23`)**: With **`< 1%`** positive rate and heavy ID/OOD shift, 1D-CNNs required **high `BatchNorm eps=5e-3` and low `momentum=0.2`**; Transformer was the most robust single family among `1D-CNN` (`7 h/fold`), `Transformer` (`28 h/fold`), and `Mamba` (`36 h/fold`).

---

## 3. Empirical Negative Results & What Failed

| Tested Hypothesis | Observed Outcome | Root Cause |
| :--- | :--- | :--- |
| **Chasing Public LB / scaling depth `>6` or `d_model > 32`** (#1, Public Top 3) | Public #1–#3 collapsed on Private; `#1` gained **`+850`** with `4L d=32` | Memorized triazine DEL building blocks rather than generalizable binding chemistry for unseen BBs & `AMA014`. |
| **BPE / SentencePiece / atom tokenizers vs. plain char-level SMILES** (#1, #5, #11) | Underperformed plain character tokenization across `#1`, `#5`, `#11` | Subword merges lock in frequent training-BB motifs and shatter on unseen scaffolds. |
| **1 month of `ZINC` pretraining** (#1) & **SOTA GNNs (`MPNN++`/`GPS++`) / `XGBoost` on OOD** (#8) | Failed (#1); beat by SMILES `MolFormer`/`RoBERTa` (#8) | `ZINC` distribution mismatched DEL chemistry; transductive `MLM + ECFP/RDKit` directly on `train + test` SMILES beat off-domain pretraining. |
| **Multi-input fusion (SMILES + fingerprints) & gated BB fusion** (#1) | Worse than pretraining SMILES to *predict* ECFP | Feeding ECFP or BB features as inputs let the network shortcut/overfit; predicting ECFP as a **pretraining target** regularized the encoder instead! |
| **`RoPE` on `Squeezeformer`, `KAN`, `IFM`, & `SHAP` selection** (#11) | `RoPE` hurt `Squeezeformer`; `KAN < MLP`; no boost from IFM/SHAP | Over-engineered inductive biases vs. simple char-token `RoBERTa`/`Transformer` + `MTR+MLM`. |
| **Training `ChemBERTa-77M-MTR` for multiple epochs** (#14) | Overfit non-shared BBs inside **`< 1` epoch** | Massive `98M`-row triazine repetition memorizes BBs after only a fraction of one pass; check every `0.01` epoch. |

---

## 4. Verified Primary Sources
- **Competition**: [Kaggle — BELKA](https://www.kaggle.com/competitions/leash-BELKA) · [Metric Update (#503232)](https://www.kaggle.com/competitions/leash-BELKA/discussion/503232)
- **1st (`Victor Shlepov`)**: [Writeup](https://www.kaggle.com/competitions/leash-BELKA/writeups/victor-shlepov-1st-place-solution-updated)
- **5th (`hengck23`)**: [Writeup](https://www.kaggle.com/competitions/leash-BELKA/writeups/mamba1-one-fold-lb0-432-5th-solution-ensemble-of-c)
- **8th (`Vlad Vinogradov`)**: [Writeup](https://www.kaggle.com/competitions/leash-BELKA/writeups/vlad-vinogradov-8th-place-private-solution-a-singl)
- **11th (`Đăng Nguyễn Hồng`)**: [Writeup](https://www.kaggle.com/competitions/leash-BELKA/writeups/ng-11th-place-solution-ssl-pretraining-multi-model)
- **13th (`looseRs`)**: [Writeup](https://www.kaggle.com/competitions/leash-BELKA/writeups/loosers-2nd-public-13th-private-solution)
- **14th (`GORNA`)**: [Writeup](https://www.kaggle.com/competitions/leash-BELKA/writeups/gorna-14th-place-solution-7th-in-public-all-we-nee)
