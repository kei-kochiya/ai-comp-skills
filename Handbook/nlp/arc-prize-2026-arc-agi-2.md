# ARC Prize 2026 — ARC-AGI-2: Conquering `85%` Offline (Coding Agents & Non-LM Looped Transformers) Post-Mortem

> **Competition**: [ARC Prize 2026 — ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2) *(Kaggle Featured Code Competition; Mar 26 – Nov 3, 2026; [official results Dec 4, 2026](https://arcprize.org/blog/arc-prize-2026-results-analysis); sequel to [ARC Prize 2025](arc-prize-2025.md) — final Kaggle year for ARC-AGI-1/2!)*  
> **Platform**: Kaggle *(offline `4× NVIDIA L4` `24 GB` each, `sm_89`, PCIe Gen3, no NVLink, `46` CPU cores, `173 GiB` host RAM, **`12 h` cap**, no internet)*  
> **Participation & Prize**: **`3,543` teams** (`12,087` entrants, `3,942` participants, `34,165` submissions) · **\$700,000** pool (`$75k` 1st + `$275k` Grand Prize + `$150k` bonus shared by all `4` teams `>= 85%` + rank prizes; Paper Track `708` submissions, up from `90` in 2025)  
> **Dataset & Metric**: `240` hidden tasks (`~120` Public / `~120` Private; public eval = `120` tasks / `172` test outputs). **`pass@2` exact match** ↑ (`2` attempts per test output; averaged across task test outputs).

---

## 1. Official Final Top-8 Leaderboard *(2025 #1 Was `24.03%` → 2026 #1 Hit `91.25%`!)*

| Rank | Team | Public | Private ↑ | Shakeup | Prize | Core Model / Paradigm |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| 🥇 **1st** | **`Yi-Chia Chen @ Fields Model`** | `87.22%` *(#2)* | **`91.25%`** | `+1` | \$75k + \$275k GP + bonus | `Qwen3.8-Flash-Next` (`gEAN-320`, INT3 GPTQ + reverse-KL QAD, `DFlash` 8L, `SGLang`) + `Codex` `2` indep. solvers → refiner |
| 🥈 **2nd** | **`Tufa Labs`** | **`88.06%`** *(#1)* | **`90.00%`** | `−1` | \$50k + bonus | `Qwen3.8-Flash-Next` (`REAP-307`, `NVFP4` Marlin, FP8 KV, 1L distilled MTP, `vLLM`) + `TieredTakeDuck` (`images`-only, `≤10` passes) |
| 🥉 **3rd** | **`I have an overfitting problem`** *(itsuitsuki)* | `77.22%` *(#10)* | **`87.22%`** | **`+7`** | \$40k + bonus | **Training-free!** `Qwen3.8-Flash-Next` `REAP-448` W4A16 AutoRound + `AZ-Focus` 50-tensor override + `Merlin` (`vLLM`) (`$450` total spend!) |
| **4th** | **`okiek`** | `75.69%` *(#15)* | **`85.56%`** | **`+11`** | \$35k + bonus | `320/512` pruned `Flash-Next` + 4/3-bit quant **repaired by on-policy RL on scales+router only** (`629M/125B`, `+7.0` pass@2); `48` sessions, `1,087–1,120 tok/s` |
| **5th** | **`Majkel1337`** | `78.89%` *(#8)* | `83.61%` | `+3` | \$25k | `NVFP4` `160/512`-pruned `Flash-Next` + K5/V6 int KV (`2.0M` tok, `28` sess.) + `TP2×PP2` + `notes.md` `64k→38k` compaction |
| **6th** | **`_hans`**\* | `73.89%` *(#23)* | `83.47%` | `+17` | \$20k | **TCW diagnosis** + **decorrelated independent 2nd attempts** (rescued `39.5%` vs `20%` same-conv retry; `+6.1/120` offline) |
| **7th** | **`nvbanana`**\* | `83.89%` *(~#3)* | `83.47%` | `−4` | \$15k | **`~6M` synthetic puzzles mined from 1588–1949 puzzle books** → SFT `Qwen3.8-27B` TTFT (`81.39` Pub) + `Flash-Next` on bottom `20%` conf |
| **8th** | **`Ravi Teja Chilakala`** | `80.56%` *(#7)* | `83.19%` | `−1` | \$15k | Untrained `Flash-Next` (`64` concurrent, `≤4` att/task), layer-error expert prune, `89%` KV in host RAM, CPU 8-bit all-reduce (`505→193 µs`), **acceptance-time scheduling** |
| 🏅 *Paper #2* | **Mithil Vakde (`Looped mdlARC`)** | `35.69%` *(post: `37.08%`)* | **`36.67%`** *(post: **`38.61%`**)* | — | \$20k Paper | **ZERO LLM!** `75.6M` (`99.8M` post-freeze) from-scratch **looped sandwich transformer** (`Rank #141` official) |
| *#168* | **Richard Freinschlag (`mRRM`)** | `39.17%` *(Semi-Priv; post `41.53%`)* | *not stated* | — | — | **ZERO LLM!** `80M` MDM+RRM + `MagicNorm` (`+105M` task embs) from scratch on `103k` NVARC puzzles (`60.2%` ARC-1 / `16.3%` ARC-2 eval) |

*(\*Official ARC Prize blog awards `#6` \$20k to `_hans` and `#7` \$15k to `nvbanana` tied at `83.47%` Private; Kaggle's LB renders `nvbanana` #6 and `_hans` #7. Note that `nvbanana`'s `83.89%` Public is the hybrid reported in their writeup.)*

*(Note the massive **year-over-year paradigm flip**: in 2025, `24.03%` was won by `103k` synthetic puzzles + vocab-shrunk `Qwen3-4B` per-task TTT. In 2026, **`Qwen3.8-Flash-Next` (`176B` = `125B` MoE/backbone + `51B` FP8 n-gram PLE table; `~6B` active; `48` layers = `36` GDN + `12` QSA; `512` routed experts, top-`10` + `1` shared)** inside a coding-agent harness swept `91.25%` with **zero test-time weight training**!)*

---

## 2. Top-3 Gold-Medal Systems: Fields vs. Tufa vs. `itsuitsuki`

### 2.1 `Fields Model` (#1, `91.25%` Priv; `arXiv:2612.07885v2`)
- **Compression (`185.5 GB` FP8 → `88.98 GB` shipped)**:
  - **`gEAN-320` frequency-weighted expert pruning** ($S_{\ell j} = \sum_x g_{\ell j}(x)\|f_{\ell j}(x)\|_2$, retaining call frequency unlike REAP): pruned `512 → 320` experts/layer — **`~58%` lower log-prob deviation** than REAP-320 (`0.022` vs. `0.053` on ARC2) and tripled 96 GB KV capacity (`1.18M → 3.51M` tok).
  - **One-shot INT3 GPTQ (`g128`, `W3A8` Humming kernel)** on routed experts only (`50` ARC2 calibration segments, `~2M` tok, `389` imgs). Kept `o_proj`, shared expert, router, embeddings, and head in `BF16` (`q/k/v`/GDN in block-FP8) — quantizing dense layers to 4-bit lost `~0.18` of `0.242` nats/tok vs. `0.016` for GPTQ experts!
  - **Reverse-KL QAD (`QAD R`)**: Froze INT3 codes/mask/PLE; trained scales, routers, shared expert & dense projections on the **student's own `T=0.7` trajectories** (`1.15B` tok, `723M` supervised) over `top-32 + 1 tail` buckets vs. unpruned 512-expert FP8 teacher → ARC2 `pass@1` jumped **`81.63 → 85.00`** (beating forward KL `82.31` by **`+2.69`**!).
- **Serving (`SGLang` fork `ycchen-tw/sglang-arc-2026`, `DP2×TP2`, `EP4`, `128` concurrent sessions)**:
  - **`HiSparse` host-RAM KV** (`2 × 5.13M` `NVFP4` KV tokens; `13,568` hot GPU tokens/req; `PLE` served in `NVFP4` `26.8 GiB` in host RAM; direct `NVFP4` verify attention `6.53 → 2.05 ms`).
  - **8-layer `DFlash` block drafter (`K=4`, `16k` draft vocab = `99.91%` coverage)** trained on `2.25B` anchors: **`1.70–2.04×` speedup** on `4× L4` (`8–13k` ctx: `1,330 → 2,343 tok/s` at C128).
  - **`TITO` (Token-In, Token-Out) + exact session resume** (parks KV + GDN state; keeps tool schema on compaction → **`97.6%–99.7%` prefix hit rate**, TTFT p90 **`3.6 → 0.59 s`**!).
- **`Codex 0.154.0` Harness Ablations (`120` public tasks)**:
  - Executing saved `transform()` vs. stated answer: **`+5.4` pts** (`p = 0.0039`).
  - **Sandbox file handover vs. written summary** (3 explorers + refiner): **`72.78% → 81.11%` `pass@2`** at equal tokens!
  - Readable grid values vs. image-only: **`85.28` vs. `51.94`** `pass@1`.
  - **Independent 2nd solver** vs. 1st alone: **`+6.11`** `[+2.5, +10.4]`.
  - **Verifier session** vs. independent 2nd solver: **`−5.97`** `[−10.6, −2.1]` *(huge anti-pattern!)*.
  - Sequential 2nd solver vs. independent: `+0.83` `[−2.9, +4.6]`.
  - **Refiner over 2 independent workspaces**: **`+2.92`** (R1) / **`+4.58`** (R2). **3rd candidate**: **`0.0`** `[−3.3, +2.9]` at `+37%` tokens!
  - Idle timeout `300 s → 9 h`: Kaggle **`78.47 → 84.31`** (`2,597 → 0` resends).
  - Selected **base `QAD R`** scored `87.22` Pub (5 runs: mean `85.64`, `84.31–87.22`); RL-patched `r4@30` (`LoRA r=8`, `40k` train budget, `3.35 GB` delta) scored `85.97` Pub (mean `85.03`).

### 2.2 `Tufa Labs` (#2, `90.00%` Priv; `Tufalabs/arc-prize-2026`)
- **Day-1 base-model jump**: Switching from RL-trained `Qwen3.8-27B` (`58.3%` Pub) to **untrained `Qwen3.8-Flash-Next`** jumped immediately to **`71.1%` (`+12.8` pts)**; harness + serving optimization added **`+17` pts** (`88.06%` Pub / `90.00%` Priv).
- **Serving (`arc-prize-2026-vllm`, `PP2×TP2` `27/21` split, `64` slots, `73.7k` ctx)**: `REAP-307` (`74.3 → 49.0 GiB`), `NVFP4` **Marlin** (`W4A16`), **`BF16` GDN state (`+24%` gen on L4)**, **FP8 KV cache** + **FP8 indexer (`+5.9%`)**, `45 GiB` host KV tier ("Park mode"), `RecoverSSM` decode tails (`551 → 33` recomputed tok/turn), distilled **1-layer MTP (`16k` vocab, `K=4`, `2.09 → 2.36` accepted)**, `CUDA_DEVICE_MAX_CONNECTIONS=32` (`+14.5%`), top-k all-gather (`6.3 → 1.0 ms`), **FULL-only CUDA graphs** (`0.935` vs `0.91` util), `536 → 803–1,000 tok/s`.
- **`TieredTakeDuck` Harness (`45` simulated 12h runs, `240` tasks, alternative vs. submitted)**:
  - *Modality (opposite of Fields' Codex!)*: `images` → `images+text` **`−2.6 ± 1.5`**; → `text` **`−6.2 ± 1.6`**.
  - *Context limit*: `summary` → `prune to half` **`−4.7 ± 1.4`**.
  - *Grids/pass*: `2 (2nd optional)` → `1` **`−3.2 ± 1.4`**.
  - *`check(fn)`*: `optional` → **`mandatory` `−2.6 ± 1.4`**; → `off` `+1.2 ± 1.8`.
  - *File tools*: `on` → `off` `+1.6 ± 1.2`; *Audit turn*: `on` → `off` `+0.7 ± 1.4`; *Passes*: `10` → `2` `−0.2 ± 1.3`.

### 2.3 `I have an overfitting problem` (#3, `87.22%` Priv, `+7` — Solo Student, \$450 Spend, Zero Training!)
- Built on public Intel `W4A16 AutoRound` (`g128`) + **`REAP-448`** (`73.61` vs. `64.86` for `512` experts on 1st attempt — **`+8.75` pts purely from freed concurrency!**) + **`AZ-Focus` 50 `BF16` tensor override** (`73.61 → 75.28`; skipped `25` routed-expert diffs lost in INT4 rounding!) + `FP8` PLE (`51 GB`) + INT4 MTP (`K=3`) + `Merlin` (`vLLM 0.30` fork, `TP2×PP2`, `64` slots, `196k` ctx, `345 → 797 tok/s`).
- **Four surgical L4 systems hacks**: (1) **`CUDA_VISIBLE_DEVICES=0,2,1,3`** to avoid PCIe Gen3 switch contention between `(0,1)` & `(2,3)` (`5.5 GB/s` each otherwise!); (2) lowered draft-verify FP32 logit chunk **`1 GiB → 32 MiB`**; (3) built GDN metadata **once** across `18` groups (`+3.2%`); (4) **hierarchical concurrency fallback** (`48 → 36 → 20` on OOM).
- **Harness**: `3` induced-rule checks (exact color palette, preserves background cells, preserves non-background count) + **refuse-once-accept-twice** submission guard; cutting context `131K → 65K` lost **`31–36` points**!
- **Extreme `N=120` variance (4 identical runs of exact same notebook!)**: Public `77.22 / 78.06 / 77.64 / 83.06` → Private **`87.22 / 88.06 / 84.31 / 83.89`**!

### 2.4 Key Distinct Ideas From #4–#8 & Acceptance-Time Scheduling
- **#4 `okiek` (`85.56%` Priv)**: Repaired pruned (`320/512`) 4/3-bit `Flash-Next` via **on-policy RL updating *only* quantization scales & router (`629M / 125B` params, `+7.0` pass@2 pts)**; `51B` n-gram PLE in shared host RAM + int8 host-memory collectives inside CUDA graphs hit `1,087–1,120 tok/s` across `48` sessions.
- **#6 `nvbanana` (`83.47%` Priv, `3rd` Pub)**: Mined **`~6M` synthetic puzzles from public-domain puzzle/recreational-math/toy/engineering books (`1588–1949`)** via Gemini OCR → specs → `GPT-OSS-120B` generators (maximizing *distinct rule count* over difficulty). Direct grid prediction with SFT `Qwen3.8-27B` (split-GPU LoRA TTFT, `81.39` Pub) + pruned `Flash-Next` Python agent only on the least-confident `20%` (`83.89` Pub).
- **#7 `_hans` & #8 `Ravi Teja Chilakala` — Train-Consistent Wrong (TCW) & Acceptance-Time Scheduling**:
  - `_hans` found **`60/71` misses were TCW programs** (passing every training demo yet wrong on test!). First train-passing program found `< 10k` tokens was **`~90%` right** vs. only **`17–29%` after `80k` tokens**! **Decorrelated independent 2nd attempts rescued `39.5%` vs. `20%` for same-conversation retries** (`+6.1/120` offline at equal tokens; `70.14 → 73.89` Pub; late 48-lane `77.64`).
  - `Ravi Teja Chilakala` independently confirmed this (**`26/28` right before `32k` tok vs. `1/8` after `96k`**), prioritized 2nd attempts for late-accepted programs (`76.9%` 1st right vs. `92.3%` in `≥1` of `4`), pruned experts by **layer output error** + in-place 4-bit re-rounding (lower KL than unpruned export: `0.2475` vs. `0.2585`), pinned `89%` of sparse-attention KV in host RAM via unified CUDA VA, and cut CPU 8-bit all-reduce **`505 → 193 µs`**.

---

## 3. Notable Non-Gold, Non-LLM & Paper-Track Paradigms

### 3.1 `Looped mdlARC` — Mithil Vakde (Paper Prize 🥈 2nd, \$20k; **ZERO LLM!**)
- **Official score**: `d768 ×6` (`75.6M` params) scored **`35.69%` Pub / `36.67%` Priv (`Rank #141` official, peaked #6 before Flash-Next!)**; post-freeze `d1024 ×6` (`99.8M` params) scored **`37.08%` Pub / `38.61%` Priv** — **crushing 2025 #1 NVARC (`24.03%` / `27.64%`), `3×` `jayachdee`'s `12.08%` looped Paper-Track submission, and matching Claude Opus 4.5 at 64K thinking (`37.64%`) with NO pretrained LLM, NO text/code, NO DSL, NO CoT, and NO task embeddings!**
- **Architecture**: `8` decoder-only blocks = **`2` prelude + `4` middle blocks looped `K = 6` times (weight-tied) + `2` coda = `28` logical layers** (`RMSNorm`, `SwiGLU`, untied head, **`14`-token vocab**). Two stabilizers: (1) normalized **prelude input injection** into passes `2–6` (learned zero-init scalar), (2) **deep supervision** exiting passes `1–5` through coda (`weight=0.3`). Plus `3` MTP heads (`weight=0.3`) for exact greedy spec decode.
- **3D RoPE & Hub-and-Spoke Attention**: **3D RoPE `(row, col, grid)`** (`grid ∈ {demo_in, demo_out, test_in, test_out}`, **no demo index!**). Each demo attends bidirectionally **only to itself + `test_in` hub** (linear cost in demo count up to `~24K` tok); test mixes self-softmax and demo-softmax via learned per-head sigmoid gate.
- **Training, Data & TTT (`~$600` pretrain: `14.1 h` on `8× B300`)**: `NorMuon` (`lr=0.00693`) on matrices + `AdamW` (`0.00125`) on 1D/embeddings/heads, WSD schedule. `3,826` families / `161,798` instances (`48k` variations + `113.6k` 2-task compositions, trained on grids only). **`80` dihedral×color transforms cycled in balanced Latin-square order**. On Kaggle (`4× L4`): **`180`-ep full-weight TTT** on all hidden demos (full-FT TTT **`32.50`** vs. LoRA **`20.83–22.50`** vs. frozen **`12.50`**!) → decode `40` views, drop input copies, top-2 vote (`+1.9` pts from top-20 likelihood re-ranking).
- **Headline ablations (`ARC Data Squeeze`, no RE-ARC, `d256`)**:
  - **Looping vs. unique depth**: `8.4M` `×6` (`28` passes) = **`66.25%`** ARC-1 vs. unlooped `32` unique blocks (`4×` params!) = **`58.63%`** (**`+7.62` pts, `4×` fewer params, `88%` FLOPs!**). Even `1.05M` `×6` hit **`49.00%`**; `18.9M` `×6` hit **`70.25%`** (`81.38%` w/ RE-ARC).
  - **Private generalization**: **Both looped models *improved* on Private** (`35.69→36.67`, `37.08→38.61`), while **every unlooped model (up to `1B`, `33.89%` best) dropped on Private!**
  - **Dropping task embeddings**: `+16.8` gain from looping (`47.44 → 64.25`) vs. only `+8.5` with embeddings (`48.13 → 56.63`).
  - *Vs. prior non-LM*: `TRM` (`~440M` total w/ embs: `44.6` ARC-1 / `7.8` ARC-2), `HRM` (`~565M`: `40.3 / 5.0`), `Loop-OWM` (`68.5 / 22.5`), `LoopViT` (`18M`, `65.8 / 14.2`, `arXiv:2602.02156`).

### 3.2 More Non-LLM / Looped / TRM / Pure-Symbolic Entries *(Kaggle, Paper Track & arXiv)*
- **`mRRM` — Masked Recurrent Reasoning Model (Richard Freinschlag, Rank `#168`, `39.17%` Semi-Private LB; `41.53%` post-deadline)**: **Zero LLM!** `80M` backbone (`8L`, `d=1024`, `2` H / `3` L cycles, `16` supervision steps) + `105M` task embeddings (`1` per puzzle + `1` demo pair in context, shrinking public-ARC emb table `610M → 0.65M`) trained from scratch on `103,223` NVARC synthetic puzzles. Combines step-1 MDM (masked diffusion, hint mask `ρ ~ U[0,1]`) + steps 2–16 RRM (on-policy resampling of own softmax tokens) + **`MagicNorm`** (pre-norm + single post-norm after all blocks; lifted TRM alone **`+13.0` ARC-1 / `+2.3` ARC-2**, `44.6/9.9 → 57.6/12.2`). Hit **`60.2%` ARC-1 / `16.3%` ARC-2** public eval (removing demo pair collapsed to `42.3/8.9`; separate H/L states hurt `58.0/15.6`).
- **Branch Weight Averaging on a Looped Transformer (`jayachdee`, `12.08` Pub LB / `11.67` T4; `22/167` eval)**: `50M` unique params (`16L` looped `2×`, `$18` pretrain on `12B` tokens). Split a 70k-step trunk into `3` branches (`hardmix/easymix/weaknessmix`) and **uniformly averaged weights** (`0.0468` val loss < every branch). Inference ablation (`solve@2` / 167): no TTT `2` → TTT 1-view `6` → 16-view vote `14` → **16-view summed likelihood `22`**. *Crucial negative*: averaging `1,096` single-rule drilled checkpoints retained `≤ 4%` gains and raised val loss `+6–27%` (cosine sim `0.06` vs. `0.64–0.77` across branches!).
- **TRM Churn Audit (Dung Claire Tran, Paper Track)**: On 120 ARC-2 eval tasks (`7M` TRM, `16` ACT steps; `9.9%` adapted pass@2), **halting at step `2/16` dropped pass@2 by only `−0.6` pts (`12.5%` of steps!)** — only `0.34%` of step-3 errors recovered by step 16 (`19` gained vs. `15` lost), while wrong grids churned `47–78%`/step (`2.1` bits entropy); even an oracle stopper gained only `0.0–1.7` pts.
- **`AlexNot` (Nicky Case & Nora Danger, Paper Honorable Mention \$2.5k)**: **Zero neural nets!** Compression-driven evolutionary program inductor. Scored **`13.33%`** on ARC-AGI-2 Public Eval at **`30` CPU-seconds (`$0.000035`/task)** — blasting all `240` Kaggle tasks in **`< 5` minutes**! Ensembling with 2025 #1 `NVARC` jumped to **`31.53%`**. *(Compare `FairlySymbolic`, Paper Track: co-evolves grid-to-graph Parser + DSL rewrite Program + Projector, `110/400` = `27.5%` ARC-1 pass@2.)*
- **`FGNS-TRM` (V. Zimovsky, Paper Track) & `TRM++` (M. Nawaz, Paper Track)**: `FGNS-TRM` (`6.57M`, zero LLM/DSL) applied Gram-Schmidt `H_color(11) ⊕ H_geom(117)` splitting + Hamilton-Hare color quotas + Finsler/sheaf/Cauchy recurrence (`0.00` official due to timeout after 1-epoch pretrain; `2/120` eval, `76.74%` dim acc). `TRM++` (`9M`, 2L recursive) reports `47%` ARC-1 / `10%` ARC-2.
- **Independent arXiv Preprints *(not on Kaggle LB)***:
  - **`LoopSight` (`arXiv:2611.28575`)**: Pure looped ViT (`4.3M–19M`) adding **Gated Prediction Memory (GPM)** ($f_n = \alpha_n p_n + (1-\alpha_n) f_{n-1}$, $\alpha_n = \sigma[-\log(n-1) + b\tanh(s_n)]$) + FiLM Asymptotic Loop Encoding → **`69.6%` ARC-1 / `16.0%` ARC-2** (`19M`; `4.3M` hit `67.4% / 13.2%`).
  - **`InfiLoop` (`arXiv:2610.11570`)**: Identified **"latent overthinking"**; `7M` model with constant-memory streaming **loop-native attention residuals** + temporal decay hit **`13.6%` `pass@2` ARC-2** (`97.9%` Sudoku-Extreme, scaling past `20,000` test-time steps).

---

## 4. Empirical Negative Results & What Failed

| Tested Hypothesis | Observed Outcome | Root Cause |
| :--- | :--- | :--- |
| **RL on `Qwen3.8-Flash-Next` at deployment budgets** (#1 Fields, #2 Tufa) | Fields `r4@30` (`40k` train): `+4.2` at `40k` yet **`−2.5 ± 2.6` at `200k`** (`−3.8 ± 1.1` on 513 tasks); Tufa GSPO: `84.3–85.3%` (inside untrained `81.8–88.1%`), `lr ≥ 2e-5` on routers collapsed | Short-budget RL teaches premature submission & less thinking (`+7.8–11.1` finished-but-wrong); continuation credit signal was too flat. |
| **Dedicated verifier session / 3rd candidate / all-agree re-refinement** (#1) | Verifier **`−5.97`** vs. indep. 2nd solver; 3rd cand **`0.0`** (`+37%` tok); all-agree wasted **`52–81%`** tokens | Verifiers suffer confirmation bias; 2 independent trajectories + 1 refiner hits the Pareto knee. |
| **Zeroing `51B` PLE, `REAP-256/128`, 4-bit dense layers, ST INT3 QAT** (#1) | PLE zeroed `88.61 → 71.11`; `REAP-128` `13.19`; 4-bit dense `~0.18/0.242` nats loss; ST QAT `−4.4%` | Keep PLE offloaded (never dropped), keep dense layers BF16, and use reverse-KL QAD with frozen INT3 codes. |
| **`4D RoPE` / `1D` pos / `K > 6` loops / LoRA TTT** (`Looped mdlARC`) | `4D RoPE` degraded all tests; `1D` dropped `44% → ~25%`; `×8/×11` saturated; LoRA TTT `20.8–22.5` vs `32.5` full | `4D RoPE` steals channels & invents false demo order; LoRA underfits from-scratch TTT on unseen rules. |
| **Task aug, grid-perception SFT, Chinese reasoning, chunked grid text** (#1) | Chunked `−10.7`; perception SFT `−3.2/−4.6`; Chinese `25` win vs `66` loss (`p=2e-5`); task aug `82.64 vs 83.98` | Pretrained English coding-agent priors degraded under unnatural formatting or narrow SFT. |

---

## 5. Verified Primary Sources
- **Official Results & Competition**: [Kaggle — ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2) · [ARC Prize 2026 Results Blog](https://arcprize.org/blog/arc-prize-2026-results-analysis)
- **1st (`Fields Model`)**: Chen & Frieder, *No Silver Bullets for Top-Ranked ARC-AGI-2 & 3 Agents* ([arXiv:2612.07885](https://arxiv.org/abs/2612.07885)) · [GitHub (`ARC-Forge`)](https://github.com/fieldsmodelorg/ARC-Forge) · [SGLang Fork](https://github.com/ycchen-tw/sglang-arc-2026) · [Kaggle Writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-agi-2-public-2nd-place-engineering-reasonin)
- **2nd (`Tufa Labs`)**: [Kaggle Writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/general-approaches-now-beat-domain-specific-tricks) · [Supplementary Ablations](https://tufalabs.github.io/arc-writeups/supplementary/overview.html) · [GitHub (`arc-prize-2026`)](https://github.com/Tufalabs/arc-prize-2026)
- **3rd (`itsuitsuki`)**: [GitHub `WRITEUP.md`](https://github.com/itsuitsuki/arc-prize-2026-arc-agi-2/blob/main/WRITEUP.md) · [Kaggle Writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/qwen3-8-flash-next-agent-w-bad-luck)
- **4th–8th**: [4th `okiek`](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/solution-scaling-qwen-3-8-flash-next-and-dots-3) · [5th `Majkel1337`](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/8th-public-place-solution-writeup) · [6th/7th `_hans`](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/spend-the-next-token-where-verification-cannot-rea) · [6th/7th `nvbanana`](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-agi-2-public-3rd-place-solution) · [8th `Ravi Teja Chilakala`](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/public-7th-make-the-model-fit-multiply-the-attem)
- **Non-LM & Paper Track**: [`Looped mdlARC` Blog](https://mvakde.github.io/blog/looped-mdlarc/) · [`Looped mdlARC` Kaggle](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/looped-mdlarc-autoregressive-transformer-trained) · [`mRRM` (#168)](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/best-solution-trained-from-scratch) · [`jayachdee` Looped WA](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793986007418) · [TRM Churn Audit](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/accuracy-saturation-and-high-entropy-churn-in-trm) · [`AlexNot` Kaggle](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/13-on-arc-agi-2-public-eval-at-0-00001-per-task) · [`FairlySymbolic`](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1794056051373) · [`FGNS-TRM`](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/fgns-trm-finsler-lie-and-sheaf-priors-arc-agi-2) · [`TRM++`](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/minimal-networks-maximum-generalization-trm-fo) · [Jack Cole (HM)](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/programs-explicit-and-implicit-a-pruned-flash-ne) · [Hazem Lashen (HM PDF)](https://storage.googleapis.com/kaggle-forum-message-attachments/3552571/54492/arc-experience-HazemLashen.pdf) · [`LoopSight` (`arXiv:2611.28575`)](https://arxiv.org/abs/2611.28575) · [`InfiLoop` (`arXiv:2610.11570`)](https://arxiv.org/abs/2610.11570)
