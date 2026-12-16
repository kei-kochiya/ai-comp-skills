# The Learning Agency Lab — PII Data Detection: High-Recall `F5` Token NER Post-Mortem

> **Competition**: [The Learning Agency Lab — PII Data Detection](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data) *(Kaggle Featured; Jan 18 – Apr 24, 2024)*  
> **Platform**: Kaggle  
> **Participation & Prize**: **`2,048` teams** (`10,518` entrants, `2,510` participants, `55,847` submissions) · **`$60,000`** (`$13k / $10k / $5k` + CPU-only Efficiency Prizes)  
> **Track**: Long-Document Token-Level NER, Extreme Recall-Weighted Micro `F5` ($\beta = 5$), `DeBERTa-v3-Large`, Whitespace/Tokenizer Alignment, Cross-Dataset Knowledge Distillation & Synthetic LLM Data  
> **Dataset**: `~22,000` MOOC student essays (`70%` reserved for test; `~25%` Public / `~75%` Private), pre-tokenized with SpaCy (`tokens` + `trailing_whitespace`). **`7` PII entity types** (`NAME_STUDENT`, `EMAIL`, `USERNAME`, `ID_NUM`, `PHONE_NUM`, `URL_PERSONAL`, `STREET_ADDRESS`) in `13`-label `BIO` format (`PHONE_NUM` & `USERNAME` rare/near-absent in train & Public LB!).  
> **Evaluation Metric**: **Micro `F5` score** ↑ ($\beta = 5$, weighting **recall `25×` ($\beta^2$) more heavily than precision** in the harmonic mean; `O` tokens omitted).

---

## 1. Official Final Top-5 Leaderboard

| Rank | Team / Winner | Public `F5` | Private `F5` ↑ | Shakeup | Core Pipeline | Primary Source |
| :---: | :--- | :---: | :---: | :---: | :--- | :--- |
| 🥇 **1st** | **`Fold Zero`** | `0.97777` *(#14)* | **`0.96988`** | **`+13`** | `10×` `DeBERTa` (`1600–2048`, `o_weight=0.05`, MSD **`+0.004`**, **cross-dataset KD `+0.005–0.01`**) + per-label `O`-thr | [Writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/writeups/fold-zero-1st-place-solution-ensemble-of-diverse-d) |
| 🥈 **2nd** | **`dott`** | `0.98043` *(#7)* | `0.96970` | **`+5`** | `6×` full-fit `DeBERTa-v3-L` predicting **`7` base classes (no `B-/I-`!)** + **scale `P(O) × 0.02–0.03`** | [Writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/writeups/dott-2nd-place-solution) |
| 🥉 **3rd** | **`Rai`** | `0.97421` *(#28)* | `0.96950` | **`+25`** | **2-stage `DeBERTa-v3-L`** (`@mpware` → comp + `@nbroad`, `lr=1e-5`) + custom rare-class val + `\n/\t` tokens | [Writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/writeups/rai-3rd-place-solution) |
| **4th** | **`- 🍎 🥧 -`** | `0.97596` *(#17)* | `0.96929` | **`+13`** | `10×` `DeBERTa-v3-L` (`Focal + BiLSTM+GRU`, train `1280` → **infer `4000`**) + **`4,600` `Llama-3-70B` essays** + `[SPACE]` | [Writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/writeups/4th-place-solution-llama3-70b-is-all-you-need) |
| **5th** | **`R & T & M`** | **`0.98439`** *(#1)* | `0.96891` | `−4` | `12×` `DeBERTa-v3-L` (`128 / 512 / 1536→4096`), `O:non-O` weight `1:10` / `1:5` | [Writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/writeups/r-t-m-5th-place-solution) |

*(**5 out of 5** podium solutions used **`DeBERTa-v3-large`**! And **4 of Top 4 jumped `+5` to `+25` ranks** on Private by prioritizing long context, synthetic data quality, and stable `O`-class thresholding over Public-LB over-tuning.)*

---

## 2. Core Winning Breakthroughs

### 2.1 Long Context (`1280–2048` → `4000` Infer) & Train-Without-Stride (`#1`, `#4`, `#5`)
- **Private LB context-length ablation (`#5`, `R & T & M`)**: `max_len 128` (**`0.960`**) → `512` (**`0.965`**) → **`1536 → 4096` (`0.967` Private single-member ensemble!)**.
- Because `DeBERTa-v3` uses **disentangled relative positional attention**, `#4` trained fast at **`max_len=1280`** (without stride!) and extrapolated cleanly at inference to **`max_len=4000, stride=1024`** — capturing the student's name in the header/signature and disambiguating cited authors/instructors across the entire essay!

### 2.2 Synthetic Data Hygiene, Cross-Dataset KD & 2-Stage Fine-Tuning (`#1`, `#3`, `#4`)
- **Cross-dataset Knowledge Distillation (`Fold Zero`, #1 — `+0.005` to `+0.010` CV & LB!)**: Instead of naively dumping noisy synthetic datasets into one pool, trained a **teacher on `@mpware` + custom `2k` data**, then trained the **student on competition + `@nbroad` data** with **`CE + KL` (`T=3, α=0.5`)**! Also added **Multi-Sample Dropout (`+0.004` Priv)**, first/last-name swap aug, **zero negative-essay downsampling**, and `o_weight = 0.05`.
- **2-stage curriculum (`Rai`, #3, `+25`!)**: Stage 1 pretrain on noisy/broad `@mpware` Mixtral → Stage 2 fine-tune on clean competition + `@nbroad` Mistral (`lr=1e-5`, `2` ep). Generated custom Mistral essays **specifically to validate zero/near-zero classes like `PHONE_NUM`**.
- **Frontier LLM generation + hard-FP paraphrasing (`#4`)**: Generated **`~4,600` synthetic essays with `Llama-3-70B-Instruct`** (vLLM + Faker + persona/tool prompts) — **a single model on those essays beat their entire prior ensemble!** Also paraphrased hard-FP instructor/character essays using **`dipper-paraphraser-xxl`**.

### 2.3 Whitespace Alignment, `7`-Class vs. `BIO`, & `F5`-Optimal `O`-Class Scaling (`#1–#4`)
- **SpaCy ↔ DeBERTa whitespace fixes**: `DeBERTa-v3`'s SentencePiece strips raw newlines/tabs, breaking address and offset alignment:
  - `#3`: Explicitly added `\n\n`, `\t\r`, `\n` tokens to the tokenizer.
  - `#4`: Replaced all `.isspace()` tokens with a custom **`[SPACE]`** token + **`unidecode`** Unicode normalization.
  - `#2`: Passed `is_split_into_words=True`, averaged subword probabilities, and ignored whitespace substrings.
- **Drop `B-`/`I-` → `7` base classes (`dott`, #2)**: Because whitespace separates words and adjacent distinct PII entities of the same class are rare, predicting `7` base classes and deterministically reconstructing `BIO` simplified the label space and avoided `B-/I-` boundary flips!
- **Aligning thresholding to `F5` (`25×` recall weight)**:
  - **Single `O`-probability multiplier (`#2`)**: Multiply **`P(O) × 0.02–0.03`** *before* `argmax` — far more stable across seed variance (`0.960–0.974` Pub) than fitting 13 separate noisy per-class thresholds!
  - **Document-level name propagation & structural repair (`#1`, `#2`, `#3`)**: Propagate confidently detected title-cased `NAME_STUDENT` tokens (no digits/underscores, len `> 1`) across the entire essay; force `\n` tokens inside `STREET_ADDRESS` (fixing `2` tokens/address); repair `B-USERNAME + . / - + B-USERNAME → I-USERNAME` and repeated-name `B-/I-` spans; apply lightweight length/character checks (`@` for `EMAIL`, `ID_NUM` `4–25` chars, `URL_PERSONAL >= 10`, `PHONE_NUM >= 9` digits → `ID_NUM`, strip honorifics `Mr/Mrs/Dr`).

---

## 3. Empirical Negative Results & What Failed

| Tested Hypothesis | Observed Outcome | Root Cause |
| :--- | :--- | :--- |
| **2nd-stage BERT / XGBoost false-positive classifier** (#3, #4, #5) | **Unanimously failed across 3 of Top 5!** | Under **`F5` ($\beta^2 = 25\times$ recall weight)**, dropping a single true positive costs `25` false positives — mirrors `mAP`! |
| **Training with strided overlapping windows** (#1, #4) | Failed (#1); capped at `0.967` Pub (#4) | Split essays lose global header/body co-reference; **train long without stride (`1280–2048`), extrapolate (`4000`) at inference!** |
| **`Longformer`, `Gemma 2B`, & causal LLMs** (#1, #4) | Too slow / worse than `DeBERTa-v3-L` | `DeBERTa-v3-L`'s bidirectional disentangled relative attention excels at token-level NER and runs fast across `~15k` test essays. |
| **MLM pretraining, layer freezing, `AWP`, label smoothing, test PL, binary 1-vs-all models** (#1, #3, #5) | All failed / gave no gain | Clean `Llama-3-70B`/distilled synthetic data and long context dominated; per-class binary models broke cross-class competition. |
| **`save_safetensors=True` with BiLSTM head** (#1) | Silent **`NaN`** corruption | Save with **`save_safetensors=False`** when exporting tied/RNN heads in HF Transformers. |

---

## 4. Verified Primary Sources
- **Competition**: [Kaggle — PII Data Detection](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data)
- **1st (`Fold Zero`)**: [Writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/writeups/fold-zero-1st-place-solution-ensemble-of-diverse-d)
- **2nd (`dott`)**: [Writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/writeups/dott-2nd-place-solution)
- **3rd (`Rai`)**: [Writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/writeups/rai-3rd-place-solution)
- **4th (`- 🍎 🥧 -`)**: [Writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/writeups/4th-place-solution-llama3-70b-is-all-you-need)
- **5th (`R & T & M`)**: [Writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/writeups/r-t-m-5th-place-solution)
