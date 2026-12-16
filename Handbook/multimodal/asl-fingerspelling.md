# Google — ASL Fingerspelling Recognition: Landmark `Squeezeformer` & `40 MB` TFLite Post-Mortem

> **Competition**: [Google — American Sign Language Fingerspelling Recognition](https://www.kaggle.com/competitions/asl-fingerspelling) *(Kaggle Research; May 11 – Aug 25, 2023)*  
> **Platform**: Kaggle *(TFLite v2.14.0 edge submission)*  
> **Participation & Prize**: **`1,314` teams** (`14,369` entrants, `1,529` participants, `19,594` submissions) · **`$200,000`** (`$100k / $40k / $20k / $20k / $20k`)  
> **Track**: Sequence-to-Sequence Landmark Recognition, ASR-Style `Squeezeformer` / `Conformer`, CTC vs. Encoder-Decoder, `RoPE` + KV-Cache, Extreme Edge Deployment (`< 40 MB` TFLite)  
> **Submission Contract & Metric**: `submission.zip` containing a **TFLite v2.14.0** model **`< 40 MB`**, running **`< 5 h`** over `~35 h` of test video *(optional `inference_args.json` loads only `selected_columns`)*. Metric: **Normalized Total Levenshtein Distance** $\frac{N - D}{N}$ ↑ (`N` = total label characters, `D` = total Levenshtein edits; `~50%` Public / `~50%` Private).

---

## 1. Official Final Top-5 Leaderboard

| Rank | Team / Winner | Public | Private ↑ | Shakeup | Architecture & Decoder | Primary Source |
| :---: | :--- | :---: | :---: | :---: | :--- | :--- |
| 🥇 **1st** | **`Darragh & Dieter`** | `0.839` *(#1)* | **`0.836`** | `0` | `2`-seed **improved `Squeezeformer` (cached RoPE) + 2L Transformer decoder** (`39,988 KB` fp16 TFLite!) | [Writeup](https://www.kaggle.com/competitions/asl-fingerspelling/writeups/darragh-dieter-1st-place-solution-improved-squeeze) · [GitHub](https://github.com/ChristofHenkel/kaggle-asl-fingerspelling-1st-place-solution) |
| 🥈 **2nd** | **`Hoyeol Sohn`** | `0.823` *(#2)* | `0.817` | `0` | `17L` `Conv1D + Transformer` (`~6.5M`) + **joint CTC (`0.25`) + Attn (`0.75`)** prefix-score decode | [Writeup](https://www.kaggle.com/competitions/asl-fingerspelling/writeups/hoyeol-sohn-2nd-place-solution-test-compare-asr-al) |
| 🥉 **3rd** | **`gezi`** | `0.819` *(#4)* | `0.809` | `+1` | `17L` NeMo **`Squeezeformer` + RoPE** (`320→160` stride) + **CTC** (`nobuco` PT→TFLite) | [Writeup](https://www.kaggle.com/competitions/asl-fingerspelling/writeups/gezi-3rd-place-solution-with-code-17-layers-squeez) · [GitHub](https://github.com/chenghuige/Google-American_Sign_Language_Fingerspelling_Recognition) |
| **4th** | **`flg`** | `0.821` *(#3)* | `0.807` | `−1` | `2×` `12L` **`Conformer` + slim 2L decoder** + TFLite **cached beam (`k=5–6`)** + **MWER FT** | [Writeup](https://www.kaggle.com/competitions/asl-fingerspelling/writeups/flg-4th-place-solution-conformer-encoder-decoder-e) |
| **5th** | `Jungwoo Park` | `0.803` *(#6)* | `0.792` | `+1` | — | — |

*(Massive **`+0.019` Private blowout** by `Darragh & Dieter`!)*

---

## 2. Core Winning Breakthroughs

### 2.1 `Darragh & Dieter` (#1, `0.836` — `+0.019` Margin): RoPE `Squeezeformer` + 2-Branch Landmark FE + TFLite KV-Cache
- **Compact `130`-keypoint 2-branch CNN frontend**: Kept `21` LHand + `21` RHand + `12` arm Pose + `76` Face (lips/nose/eyes) `(x, y, z)` landmarks. Passed through `5` `Conv2D + BN + Linear` extractors (`1` all-landmarks `208`-d + `4` per-region `52`-d concatenated to `208`-d → **`+0.005` CNN FE + `+0.003` 2-branch**).
- **Improved `Squeezeformer` encoder + 2L Transformer decoder**:
  - Removed temporal U-Net squeeze/time-reduction; replaced relative PE with **cached Llama-style RoPE** (**`~2×` faster training, `~3×` faster TFLite inference, `−20%` params, `+0.003`**); replaced Macaron pre-LN with learnable scale+shift.
  - **2-layer Transformer decoder** (`+0.003` over CTC) + **auxiliary reversed-sequence causal decoder loss** + encoder first-token **confidence head** trained on clipped OOF normalized Levenshtein distance (`+0.002` PP).
- **Landmark-specific regularization & augmentations**:
  - **`CutMix`** (same-signer timewise, **`+0.005`**), **`FingerDropout`** (zero `2–6` fingers over `2–3` windows, **`+0.005`**), **`Face/PoseDropout` (`+0.005`)**, decoder-input masking (`+0.003`), `~5%` all-hand dropout, L/R flip, time resize/warped window resize, spatial affine.
  - **Handling repetitive supplemental data (`50k` samples, only `500` unique phrases!)**: Using all `50k` hurt; **sampling `1` sample per phrase group (`500`/epoch)** alongside `50k` train samples eked out `0.838 → 0.839` *(while #3 weighted supplemental at `0.1` + `10`-ep train-only FT)*.
- **Train in PyTorch, manually port to TF/TFLite `fp16` (`39,988 KB`!)**:
  - **CRITICAL precision rule**: Training in `fp32` and post-converting to `fp16` TFLite caused **`~0.010` drop**! Train with **native `fp16` mixed precision** so weights adapt to `fp16` quantization (`+0.003` deeper model via `fp16`).
  - **Variable-length padding masks per layer (`+0.005`)** + **TFLite decoder KV-cache & early stopping (`+0.005`)** unlocked a `2`-seed ensemble inside `40 MB` and `5 h`. *(Note #3 PyTorch was `3–4×` faster than TF and ported via `nobuco`.)*
- **Expected-Levenshtein dummy-phrase fallback (`+0.006`!)**: Replaced corrupted/short clips (`confidence < 0.15` or `< 15` frames) with `'2 a-e -aroe'` *(and #4 used `' a-e -are'` when `frames < 50` & `hand_frames <= 3`, `+0.005`)* — optimal centroid string under normalized Levenshtein distance!

### 2.2 Joint CTC-Attention, Long Schedules & MWER Fine-Tuning (`#2`, `#3`, `#4`)
- **CTC-Attention joint prefix-score decoding (`Hoyeol Sohn`, #2)**: Trained `Conv1D + Transformer` (`MAX_LEN=768`, `stride=2`) jointly with CTC (`0.25`, 1L GRU) + Attention (`0.75`, CCE label smoothing `0.1–0.25`); decoding with **joint prefix scoring (`CTC weight=0.3`) added `+0.007–0.008`**! Single-model TFLite runtimes: `CTC greedy (~40 m) < Attn greedy ≈ CTC beam (~1 h 20 m) ≤ Joint greedy (~1 h 30 m)`.
- **Long `400`-epoch schedules (`#2`, `#3`)**: `#3` gained **`+0.004` Pub / `+0.002` Priv** extending `300 → 400` epochs with `AWP` (`fp32`). `#2` explicitly warned **not to filter augmentations at `60` epochs** — strong augmentations only pay off at `400` epochs!
- **Cached beam search + MWER fine-tuning (`flg`, #4)**: Custom TFLite cached beam search (`k=5–6`, length penalty `0.15`, **`+0.005`**), random target-token replacement (**`+0.008`**), and **Minimum Word Error Rate (MWER) fine-tuning** (`+0.005` greedy, `+0.001–0.002` ensemble).

---

## 3. Empirical Negative Results & What Failed

| Tested Hypothesis | Observed Outcome | Root Cause |
| :--- | :--- | :--- |
| **`fp32` training → post-hoc `fp16` TFLite conversion** (#1) | **`~−0.010` drop** | Without `fp16` mixed-precision training, weights/activations suffer quantization drift under strict TFLite `fp16`. |
| **Dumping all `50k` supplemental rows into training** (#1) | Hurt generalization | Only `500` unique phrases repeated `100×` caused severe decoder phrase memorization; sample `1`/phrase/epoch or downweight `0.1` + train-only FT. |
| **Auxiliary CTC loss on `Squeezeformer`/`Conformer` enc-dec** (#1, #4) | Hurt accuracy *(contrasted with #2's joint CTC-Attn decoding)* | Without joint CTC-Attention decoding, auxiliary CTC interfered with pure autoregressive decoder alignment. |
| **`AWP` in `fp16` mixed precision** (#1, #3) | **`NaN` crashes** | Adversarial weight perturbations overflow `fp16` gradient scale (worked in `fp32` for #3). |
| **RNN-Transducer (`RNN-T`)** (#2) | Harder to optimize & lower accuracy | Unfavorable accuracy/speed vs. joint CTC-Attention or pure Transformer decoder on TFLite CPU. |
| **TTA (flip/stretch), hidden-layer Mixup, `SpecAugment++`, label smoothing** (#1) | All failed / hurt | Under fixed `5 h` TFLite cap, extra ensemble/encoder capacity beat TTA; #4 also dropped `z`-coords. |
| **Short-epoch (`60`-ep) augmentation ablation** (#2) | Wrongly discarded winning augmentations | Heavy landmark regularization needs `300–400` epochs to pay off. |

---

## 4. Verified Primary Sources
- **Competition**: [Kaggle — ASL Fingerspelling Recognition](https://www.kaggle.com/competitions/asl-fingerspelling)
- **1st (`Darragh & Dieter`)**: [Writeup](https://www.kaggle.com/competitions/asl-fingerspelling/writeups/darragh-dieter-1st-place-solution-improved-squeeze) · [GitHub](https://github.com/ChristofHenkel/kaggle-asl-fingerspelling-1st-place-solution)
- **2nd (`Hoyeol Sohn`)**: [Writeup](https://www.kaggle.com/competitions/asl-fingerspelling/writeups/hoyeol-sohn-2nd-place-solution-test-compare-asr-al)
- **3rd (`gezi`)**: [Writeup](https://www.kaggle.com/competitions/asl-fingerspelling/writeups/gezi-3rd-place-solution-with-code-17-layers-squeez) · [GitHub](https://github.com/chenghuige/Google-American_Sign_Language_Fingerspelling_Recognition)
- **4th (`flg`)**: [Writeup](https://www.kaggle.com/competitions/asl-fingerspelling/writeups/flg-4th-place-solution-conformer-encoder-decoder-e)
