# ARC Prize 2026 — ARC-AGI-3: Interactive Long-Horizon Agents & Symbolic World Models Post-Mortem

> **Competition**: [ARC Prize 2026 — ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3) *(Kaggle Featured Code Competition; Mar 26 – Nov 3, 2026; [official results Dec 4, 2026](https://arcprize.org/blog/arc-prize-2026-results-analysis); inaugural interactive agent benchmark!)*  
> **Platform**: Kaggle *(offline **`1× RTX PRO 6000` Blackwell `96 GB`**, `sm_120`, `46` CPU cores, `175 GiB` host RAM, **`9 h` cap**, no internet)*  
> **Participation & Prize**: **`4,923` teams** (`18,390` entrants, `5,600` participants, `64,043` submissions) · **\$850,000** pool (`$150k` Progress Prizes + **`$700k` Grand Prize unclaimed**; `$75k` across 2 open-source milestones)  
> **Task & Metric**: Explore and beat unfamiliar, **uninstructed** turn-based `64×64` visual games (`ACTION1–7` + `RESET`; public dev = `25` games / `183` levels; hidden run ≈ `110` concurrent games) with **zero rules or goals given upfront**. Metric: **Relative Human Action Efficiency (RHAE)** ↑ (`0–100%` averaged across games; `100%` = beating every level at human action efficiency; penalizes wasteful exploration).

---

## 1. Official Final Top-5 Leaderboard *(Unclaimed \$700k Grand Prize)*

| Rank | Team | Public | Private ↑ | Shakeup | Prize | Core Model / Paradigm |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| 🥇 **1st** | **`Tufa Labs`** | `70.24%` *(#2)* | **`72.56%`** | `+1` | \$40k | `Qwen3.8-Flash-Next` (**uneven learned `joint205` experts**, INT4 KV, `BF16` GDN, 1L MTP `K=3`, `vLLM`) + **`Seal` (`optional` world model + `framediff`)** |
| 🥈 **2nd** | **`Yi-Chia Chen @ Fields Model`** | **`75.56%`** *(#1)* | **`71.16%`** | `−1` | \$15k | `Qwen3.8-Flash-Next` (`gEAN-320`, INT3 GPTQ + `QAD R`, `DFlash` 8L, `SGLang`, `TITO`) + **`Codex` persistent files + `6 h` in-place RL swap** |
| 🥉 **3rd** | **`NVARC3`** *(NVIDIA)* | `60.95%` *(#3)* | **`59.30%`** | `0` | \$10k | `Qwen3.8-Flash-Next` (`512→320` + vocab trim + QAD + GSQ) + CPU KV offload (`96` games) + `~2,000` synthetic games |
| **4th** | **`xz`** | `58.59%` *(#4)* | `56.68%` | `0` | \$5k | Intel W4A16 AutoRound `Flash-Next` (`28` sess., `~1,600 tok/s`), **QSA-indexer block eviction** (`20%` least-selected), 4-bit KV, scaled FP16 GDN, K=4 MTP |
| **5th** | **`Grigoriy Zatravkin & co`** | `54.55%` *(#6)* | `55.67%` | `+1` | \$5k | `400/512` → **live mid-run load of `112` cold experts** (`50.48→54.55` Pub, `110→45` sess., `600→3,500 tok/s`), SM120 kernels, int4 KV + host tier |
| **6th** | `fses91` *(`the last dance`)* | `54.52%` *(#7)* | `54.27%` | `+1` | — | NVFP4 `REAP-320` (65/35 prefill/decode calib), vocab `248k→65k`, FP8 linear-attn in-proj only, 4-bit KV, 36%-shorter Duck prompt |

*(Notice the **exact same two teams finished 1–2 on both ARC-AGI-2 and ARC-AGI-3 in reverse order** — using the **exact same `176B` model** `Qwen3.8-Flash-Next` with a **unified coding-agent harness** across static puzzles and interactive games, proving "symbolic modeling outside the weights" dominates!)*

---

## 2. Top-3 Gold-Medal Systems

### 2.1 `Tufa Labs` (#1, `72.56%` Priv; `Tufalabs/arc-prize-2026`)
- **Progression**: Milestone 1 `Duck` (`1.3%`, later `~10.5%` / `4.05%` RL `27B`) → `Qwen3.8-Flash-Next` (`18.8%` → **`70.24%` Pub / `72.56%` Priv**; speculative decoding was the single largest jump `+18.0` pts!).
- **Uneven learned expert pruning (`joint205`)**: Started from `REAP-307` (`72` ARC3 games), then learned **`48 × 307` continuous expert dials** via KL distillation vs. the `307` model (`800` updates on `8× B200`, annealing `307 → 205` mean, min `100/layer` → **`108–268` experts/layer**, `9,840` total), jointly training routers + `r=8` LoRA on shared expert/attention (`372` weights merged; routed experts frozen). Freed **`~11.8 GiB` extra KV pool** — slightly weaker per step than `307`, yet **faster inside `9 h`**!
- **Aggressive `1× RTX PRO 6000` serving (`vLLM` fork, `80` slots, `181k` ctx, `50 GiB` host KV tier)**:
  - **`BF16` GDN state**: **`+36%` generated tokens** (halves block `3,136 → 1,600`).
  - **Randomized-Hadamard asymmetric `INT4` KV cache** (`288 B`/tok/head/layer vs. `1,024 B` bf16): **`+31.4%` generated**!
  - **FP8 indexer compressed-key cache**: **`+5.6%` generated**; **custom `sm_120` CUDA kernels (`XKB_*`)**: **`+18.3%`** (`2.84K → 3.36K tok/s`); **PyTorch expandable segments + `cuMem` KV**: replay OOMs **`10 → 0`**; **1L distilled MTP (`16k` vocab, `K=3`, `1.81 → 2.00` accepted)**: RTX replay **`1,463 → 2,216 tok/s` (`+51%`)**.
- **`Seal` Harness Ablations (`108` simulated 9h runs, `32` weighted games, read at `8:40`, alternative vs. submitted)**:
  - **World model (`optional`)**: → `mandatory` **`−3.5 ± 2.0`**; → `none` **`−2.7 ± 2.1`**; → `none, no file tools` **`−4.2 ± 2.0`**! *(Dynamics: `none` leads early by `+2.7/+3.9` at `~2 h`; `optional` overtakes at `~5–6 h` and leads by **`+3.8/+5.7`** at `10 h` — using `~23K` actions vs. `~41–45K` for `none`!)*
  - **Board image (`on`)**: → `off` **`−2.7 ± 1.6`** overall (**`−6.2 ± 2.4`** without world model/file tools!).
  - **Stated costs**: → `not stated` **`−1.9 ± 1.6`** (`p = 0.023`).
  - **`framediff` (MDL edit script)**: Converts `(frame_t, frame_{t+1})` via `128×128` FFT dihedral cross-correlation + 2D Kadane + `MaskedMove` into self-checking NumPy (`16` bits / `53 ms` median from prev frame); **`+4.0 ± 2.4`** when agent lacks world model & file tools, neutral (`−0.7 ± 1.6`) when optional world model is enabled.
  - *`re-arc-3` synthetic game gen (`270` games total)*: Decoupled **seed → idea → full spec → Codex implementation + solver** (direct prompting caused Codex to copy example mechanics!).

### 2.2 `Fields Model` (#2, `71.16%` Priv / `#1` Pub `75.56%`; `arXiv:2612.07885v2`)
- Ran **zero test-time weight updates** and **no learned exploration policy** — `110` concurrent `Codex 0.154.0` games on `1× RTX PRO 6000` (`240k` ctx, `24,576` thinking cap, `11.71M` logical `NVFP4` host KV tokens, `INT5` PLE `32.8 GiB`, cache hit **`9.8% → 95.3%`**, throughput **`478 → 1,461 tok/s`** without spec, plus `DFlash` 8L `K=4` `2.902` accepted drafts/cycle).
- **Persistent workspace files across context windows**: `notes.md` (confirmed rules, ruled-out hypotheses, current attempt), `lib/` (reusable scripts, `tk5` moving-camera helper **`+4.5` `[+0.6, +8.2]` at `300k`**), `scripts/`, `levels/`. Sends `act do` batches (`1–2` actions to test a hypothesis; `10–20` once known; stops on score change). Dynamic compaction `0.9P/n` clamped to **`100k–150k`**.
- **In-place mid-run RL weight swap (`v40`, `75.44` Pub)**: Swapped **`v8@20` (`516` tensors, `3.35 GB` delta)** in place at **`6 h`** (`24 s` preload, **`0.33 s` pause**, zero speed/acceptance drop!).
- **Key harness ablations (`25` public games)**:
  - **Harness bake-off (`6 h`)**: Duck `5.46`, Tycho `10.24`, NOOA `17.73` vs. **plain `Codex` `69.73`**! At `150k` tok/game Duck led (`36.1 vs 21–23`), while at `800k` tok/game `Codex` won (`64.7–70.0 vs 57.8`).
  - **Compact in context vs. rebuild fresh window (`2 h`)**: **`38.68` vs. `21.71`** (rebuilding blew `46.3M` vs. `12.9M` re-prefill tokens!).
  - **Effort `medium` vs. `low`**: **`+20.97`** `[+11.23, +32.43]`.
  - **Animation rendering**: **Per-frame PNGs (`768 px`) `18/24`** correct vs. MP4 `11–15`.
  - **High-end LB variance warning**: Across `50` runs, Pub/Priv Spearman $\rho = 0.97$, **falling to `0.77` (last `20`) and `0.19` (last `10`)**! Unselected `v38` (`70.96` Pub) actually scored **`76.34` Private**! Rerunning exact selected `v35` shifted `5.94` pts Public (`71.07–77.01`) yet only `0.18` pts Private (`74.56–74.74`).

### 2.3 `NVARC3` (#3, `59.30%` Priv; NVIDIA)
- Built on Duck + `Qwen3.8-Flash-Next`: (1) CPU KV-cache offload scaled concurrency **`~20 → 96` games**; (2) `128K` context + persistent Python interpreter + level/history summaries across trimming; (3) generated **`~2,000` synthetic games** (refined with Argon) and trained on verified wins; (4) pruned `512 → 320` experts + trimmed vocab + QAD + GSQ quantization.

---

## 3. Notable Paper-Track & Non-Gold Paradigms *(Symbolic Modeling Outside the Weights!)*

1. **`PRO-LONG` — 1st Paper Award (\$50k; `arXiv:2607.20064`, `alexisfox7/PRO-LONG`)**:
   - Minimalist **`~30`-line prompt**, zero subagents: **appends every step's action, header, and full verbatim `64×64` ASCII board to an append-only `./logs.txt`** (up to `320K` lines / `10M+` accessible tokens — **never summarized on write!**). Agent queries `logs.txt` with `python3` / `grep` / `regex`.
   - **Results (`25` public games, `500` actions)**: **`+18.0 pp` average** over `No-Log` coding agent across frontier models (GPT-5.5 `24.0% → 41.2%`, `5.8×` fewer billed tokens vs. WorldModeler; Opus 4.6 `21.4% → 42.4%`; Fable 5 `60.4% → 76.1%`, **`4.2×` fewer tokens** vs. Schema; at `2,000` actions Fable 5 hit **`94.6%` pass@1 / `97.4%` best@2** at `>3×` lower cost).
   - **Tool ladder (GPT-5.5)**: `Read` only **`23.1%`** → `+Grep` `27.2%` → **`+Python` `38.3%`** → `+Write/Edit` **`41.2%`**. Even lowering compaction threshold `244K → 64K` kept PRO-LONG flat (`41.2% → 44.3%`) while `No-Log` degraded monotonically!
2. **`OPINE-World` — 3rd Paper Award (\$5k; `arXiv:2607.01531`)**:
   - Dual-level world model: persistent **qualitative natural-language proto-model** (partial/rejected hypotheses) + **modular executable Python simulator/planner** + **Bayesian belief state $\hat{S}_B$** tracking empirical effect entropy per `(object_type, action, context)`. In deterministic games, **high outcome entropy = missing state distinction (ontology error)** → triggers `@fluent` split & active exploration!
   - **Results (`25` public games, `2,000` actions)**: GPT-5.5 high **`0.5% → 84.3%`** (`21/25` games); Opus 4.8 high **`1.5% → 78.4%`** (`20/25`). Removing $\hat{S}_B$ dropped **`−20.24 pp`** (`78.4% → 58.2%`); removing persistent NL crashed 5-game slice **`55.8% → 17.2%`**! *(Caveat: extreme cost — **\$17,334** / `$693` per game for GPT-5.5 high!)*
3. **`SARBLOH` (`arXiv:2611.06793`)**: Zero-parameter **`O(HW)` `35 ms` perception engine** extracting object inventory + bipartite temporal tracking + proven geometric invariants (`100%` transfer on `23` held-out games vs. `6–50%` for single-frame affordance guesses!). Cut token use **`89.4%`**, rubric `3/28 → 25/28`, **`16.53%`** on hidden Kaggle `9 h` (`13.7×` Milestone 1 winner).
4. **`Algebraic World Model` (`arXiv:2610.40503`, arXiv preprint)**: Turns Python exploration hypotheses into category-theory-simplified **Lean 4** formal models — formally proves goal impossibility (`6/6` vs. `0/12` frontier baselines) and clears all `183/183` public ARC-AGI-3 levels at **`99.9`** score using only **`43%`** of human actions!
5. **Non-LLM World Models & Training-Free Graph Baselines *(Paper Track)***:
   - **`WARC` (Ku Onoda et al., Honorable Mention \$2.5k)**: `35M` action-conditioned ViT predicting next cell frame from last 3 frames/actions, **updating all weights via gradient descent after *every* transition** + novelty graph explorer. `0.20` Pub LB; tripled closed-loop efficiency **`0.15 → 0.46`** (`2.5×` vs. frozen); MechEval `69%` vs. `18%` frozen *(GRU recurrent variant failed to replace per-transition GD)*.
   - **`Hearing JEPA` (F. Patry)**: `23.6M` block-causal JEPA (`0.16` Pub LB) trained from scratch on 7k procedural games + synthetic audio channels from frame diffs (`toc/ding/buzz`) + 12-step imagination planning (raised unseen winning-gesture recovery `48% → 54%`, though learned critic judges collapsed in multi-step rollouts).
   - **Training-Free Graph Baselines**: *Frame-Graph Exploration* (H. Luo, **`0.26` Pub LB**): CPU MD5 frame hashing + BFS + **border-ticker clock masking** (`0.308` vs. **`0.024`** without masking!). *Simplicity Wins* (`0.55` on 25 public games, `6/25` solved at 500 seeds; `0.19` without verified replay registry): `80`-line graph search beat 30+ complex variants because quadratic RHAE `(human/agent)^2` punishes wasted early actions.

---

## 4. Empirical Negative Results & What Failed

| Tested Hypothesis | Observed Outcome | Root Cause |
| :--- | :--- | :--- |
| **RL on `Flash-Next` & Tufa continuation diagnostic** (#1, #2) | Tufa PPO/DPPO: **`p = 0.61–0.92`**; longer GRPO **collapsed `5.04% → 0.071%`**; Fields `v5` raised seed pass `0.19 → 0.61` yet crashed full-game RHAE **`−22.3` pts (`658 vs 27` resets!)** | Forking `1,186` rollouts from `76` restored states showed winning vs. failing first replies yielded `49.8%` vs. `46.9%` (`+2.91 pp`, CI crosses `0`) — flat credit signal! |
| **MoE RL without routing replay** (#2) | Independent trainer routing matched only **`44.9%`** of top-10 serving experts; `k3` KL `0.065` | Replaying logged top-10 expert IDs halved `|Δ log p|` (`0.092 → 0.045`) and cut `k3` KL **`0.065 → 0.0075`**. |
| **Compacting at every cleared level** (#2) | **`32.08` vs. `36.20`** (`90` min) | Early wrong rules get baked into summaries and persist across levels. |
| **Read-only reviewer subagent** (#2) | **`81.23` vs. `82.85`** (`9.6%` tokens spent) | `26%` of verifiable reviewer findings were wrong; `39%` arrived after the level had already cleared (20m trigger). |
| **Weight-space programming (`arXiv:2611.16981`) vs. Python** | `57k` compiled RNN hit `56%` held-out vs. **`97–100%`** Python players; PPO destroyed compiled weights | Direct symbolic Python programs far outperform brittle hand-compiled network weights. |

---

## 5. Verified Primary Sources
- **Official Results & Competition**: [Kaggle — ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3) · [ARC Prize 2026 Results Blog](https://arcprize.org/blog/arc-prize-2026-results-analysis)
- **1st (`Tufa Labs`)**: [Kaggle Writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/general-approaches-now-beat-domain-specific-tricks) · [Supplementary Ablations](https://tufalabs.github.io/arc-writeups/supplementary/overview.html) · [GitHub (`arc-prize-2026`)](https://github.com/Tufalabs/arc-prize-2026) · [vLLM Fork](https://github.com/Tufalabs/arc-prize-2026-vllm)
- **2nd (`Fields Model`)**: [arXiv:2612.07885](https://arxiv.org/abs/2612.07885) · [GitHub (`ARC-Forge`)](https://github.com/fieldsmodelorg/ARC-Forge) · [Kaggle Writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/arc-agi-3-2nd-place-solution)
- **3rd (`NVARC3`)**: [Kaggle Writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/arc-agi-3-nvidia-team-solution)
- **4th–6th**: [`xz`](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-4th) · [`Grigoriy Zatravkin & co`](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/6th-public-54-55-let-the-model-tell-you-where-t) · [`fses91` (#6)](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-7-short-overview)
- **Paper Track & Niche**: [`PRO-LONG` (`arXiv:2607.20064`)](https://arxiv.org/abs/2607.20064) · [`OPINE-World` (`arXiv:2607.01531`)](https://arxiv.org/abs/2607.01531) · [`WARC` (HM)](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1792140364001) · [Daniel Franzen (HM)](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/efficient-long-context-for-arc-agi-3) · [*The Idea Gap* (HM)](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/the-idea-gap-why-open-llm-agents-fail-new-env) · [`Hearing JEPA`](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/listening-to-the-game-a-hearing-jepa-world-model) · [Frame-Graph Exploration](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/frame-graph-exploration-a-training-free-baseline) · [Simplicity Wins](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1791446759545) · [`SARBLOH` (`arXiv:2611.06793`)](https://arxiv.org/abs/2611.06793) · [`Algebraic World Model` (`arXiv:2610.40503`)](https://arxiv.org/abs/2610.40503) · [`WSP` (`arXiv:2611.16981`)](https://arxiv.org/abs/2611.16981)
