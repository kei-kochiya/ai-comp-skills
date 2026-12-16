# Zalo AI Challenge 2026 — LifeMate: Top Solutions & Spoken Tool-Use Agent Post-Mortem

> **Competition**: [Zalo AI Challenge 2026 — LifeMate Track](https://challenge.zalo.ai/) (*"Agentic AI That Turns Your Voice Into Action"*; 21-day sprint; Private test submitted Nov 20–23, 2026; awarded at Zalo AI Summit Dec 12, 2026; `> 2,300` teams registered across both tracks; \$12,000 combined cash pool — \$3,500 + NVIDIA RTX PRO 2000 Blackwell 16GB for 1st, \$2,500 for 2nd per track)  
> **Platform / Intake Note**: Zalo AI (8th annual edition; ingested directly from official top-2 finalist posters plus 1st-place primary writeup and repository)  
> **Track**: Multimodal Spoken Tool-Use Agents, Dual-ASR Fusion, Compact CoT Distillation & On-Device LLM Serving  
> **Compute & Runtime**: Offline (`--network none`), `1× NVIDIA GPU` (reference `32 GB` VRAM), `≤ 30 s` per sample, compact open LLM (`< 6B` total / `< 5B` LLM constraint reported on posters; both finalists shipped `Qwen3.5-4B` — `4,205,751,296` text params)  
> **Training Data Gap**: Official training data provides audio, user context (time/location/profile), conversation history, connected app JSON tool schemas, and gold tool calls — **no chain-of-thought (CoT) traces**; test introduces **unseen apps** not in train  
> **Evaluation Metric**: Strict final-state gate × call F1:
> $$\text{score} = \begin{cases} 0 & \text{if final simulator } \texttt{state\_hash} \neq \text{gold} \\ \mathrm{F1}(\text{calls}, \text{gold calls}) & \text{otherwise} \end{cases}$$

---

## 1. Official Final Leaderboard & Top-2 Contrast

One wrong argument value (`set_ac(room, temp=25)` vs. `temp=26` — `97%` identical text) changes `state_hash` and scores **`0` points**. The top two teams both converged on `Qwen3.5-4B` + `Gipformer` (Zipformer RNN-T), yet chose **two distinct ASR-to-agent fusion architectures** — *late fusion inside thinking* (#1) vs. *early context-aware N-best rewriting* (#2):

| Final Rank | Team (Members) | Final Score | Public LB | ASR Front-End | Agent & Post-Training | Primary Sources |
| :---: | :--- | :---: | :---: | :--- | :--- | :--- |
| 🥇 **1st** | **TrustedAI** (Nguyễn Chí Nguyện, Võ Hoàng Minh Trí, Nguyễn Trung Hậu, Lê Văn Duy) | **72.4%** *(ceremony report via Znews)* | **82.76** *(cached ASR `80.20` vs. live Docker `78.19` before FP32 fix)* | **Dual-ASR**: `Gipformer v3` RNN-T (7-seed weight soup, CPU ONNX, Underthesea NER hotwords; val WER `5.27%`) + `Whisper large-v3-turbo` (TTS FT, **FP32 deterministic** GPU; val WER `9.62%`); **oracle min-WER `3.86%`** | **Fusion-in-Thought**: single `Qwen3.5-4B` ReAct agent (`16,384` ctx, `1,024` think budget/round); agree→1 line, disagree→both labelled lines; **blind-teacher compact CoT factory** + **per-part weighted SFT loss** + **exact rank-concatenated 3-LoRA merge** (`3 × r=32 → r=96`, `full248`, `0.40/0.40/0.20`) | [GitHub (`UnternAI/ZAIC2026-LifeMate`)](https://github.com/UnternAI/ZAIC2026-LifeMate) · [HF LoRA](https://huggingface.co/UnternAI/Qwen3.5-4B-LifeMate-t3m-LoRA) · Official Poster |
| 🥈 **2nd** | **Oldschool** / ProPTIT Club (Đặng Phương Nam, Nguyễn Duy Dũng, Nguyễn Thị Uyên, Lê Bá Hoài, Nguyễn Văn Tuệ) | **71.37%** *(ceremony report via Znews)* | **77.75** *(API ref: `Gemini 3.8 Flash` raw audio `87.86`)* | **Single-ASR + Rewriter**: `Gipformer 1.5` (68M RNN-T) FT on train + synthetic TTS (`dev150` WER `17.65% → 10.30%`), emits **8-nbest** → **`Qwen3.5-4B` LoRA rewriter v2** (`10.30% → 6.79%` WER) + **appended raw spans** | **Listen → Rewrite → Act**: second `Qwen3.5-4B` LoRA sharing the same base model, trained on `70k` (`pool 4`, `~17.5M` tokens) simulator-verified & 2×-consensus-filtered synthetic traces (`DeepSeek Flash` / `GPT-6 Luna`) + **inference-time budget forcing** (`+2.48` Pub) | Official Poster |

*(Note: Official Public LB scores come from both finalists' posters and TrustedAI's repo; final ceremony scores `72.4%` vs. `71.37%` are reported by Znews, official media partner of Zalo AI Summit 2026.)*

---

## 2. Core Why-It's-Hard & Oracle Diagnostics

1. **ASR is the #1 accuracy bottleneck**:
   - Oldschool measured a consistent **`~10`-point drop** when running the *exact same* agent on ASR transcripts vs. gold text (e.g., `pool 4` `0.763` gold vs. `0.647` ASR on `dev150`).
   - TrustedAI ran an **oracle per-utterance min-WER check** on their validation split: `Gipformer` alone = **`5.27%`**, `Whisper large-v3-turbo` alone = **`9.62%`**, **oracle pick = `3.86%`** (`-1.41%` absolute below `Gipformer`!). Even though Whisper was nearly `2×` worse overall, it excelled on **English words and foreign names embedded in Vietnamese speech** (e.g., `"bật AC"` → Gipformer `"ây xi"`, `"Leo Park"` → Gipformer `"lê pác"` vs. Whisper `"Lee Park"`, `"thuê"` vs. `"thu"`).
2. **Validation trap — seen speakers/apps inflate dev**:
   - Oldschool noted `dev150` (150 held-out train tasks) shared speakers and apps with train and gave optimistic readings, whereas `unseen` (**377 tasks on 4 public apps not in train**) tracked the official Public LB much more faithfully.
   - TrustedAI tracked three separate val slices: `seen apps`, `new apps`, and `new apps + renamed tools`, plus **lineage-based dropping** (`drop_lineage` on regex-parsed session IDs) so no derived synthetic/ASR variant of a held-out session leaked into train.
3. **Relative Vietnamese time expressions**:
   - Phrases like `"tối mai"`, `"thứ Hai tuần sau"`, or `"họp 19:00 tối mai, nhắc trước 30 phút"` cause calendar-math errors in 4B LLMs. TrustedAI built a **deterministic Python temporal-IR resolver** (`modules/agent/v9/`) to compute exact ISO timestamps & durations (`20:00–22:00 → 120 min`) while the LLM decides which spoken date/event the user meant.

---

## 3. Winning Architectures & Verified Ablations

### 3.1 TrustedAI (#1, `82.76` Public / `72.4%` Final): Fusion-in-Thought + CoT Factory + Exact LoRA Soup

#### Cumulative Public LB Progression (TrustedAI)

| Step | Pillar | Public LB | Gain |
| :--- | :--- | :---: | :---: |
| No CoT, fine-tuned `Qwen3.5-4B` | Baseline | `62.15` | — |
| `+` teacher CoT | Efficient CoT | `67.64` | **`+5.49`** |
| `+` CoT on ASR, budget-capped | Efficient CoT | `70.43` | **`+2.79`** |
| `+` both ears (`Whisper` added) | Fusion | `72.63` | **`+2.20`** |
| `+` hard cases (time, free text) | Efficient CoT | `78.19` | **`+5.56`** |
| `+` guided CoT (note & gates) | Efficient CoT | `80.20` | **`+2.01`** |
| `+` merge of 3 runs into 1 model (`t_3m`) | Merge | **`82.76`** | **`+2.56`** |

1. **Late Fusion-in-Thought with Agreement-or-Dual Rendering (`agree_or_dual_v1`)**:
   - *Key insight*: An upfront ASR rewriter decides **too early** — many ambiguous words only resolve *after* reading the phone's tool response (e.g., Gipformer `"phường ... thuê"` vs. Whisper `"Phương ... thu"` resolves only when the contacts tool returns `"Phương · landlord"` → `"thuê nhà"`!).
   - Both ASRs run (`Gipformer` ONNX on CPU + `Whisper` FP32 on GPU in parallel across CPU/GPU). Words are aligned via **Levenshtein DP over normalized equivalence keys** (`equiv.tok_keys`, merging contiguous diff spans and verifying lossless reconstruction with `coverage_ok`).
   - If aligned keys **agree** → emit **one clean transcript** inside `<user_speech>` (zero wasted tokens). If they **disagree** → emit **both raw labelled transcripts** (`gipformer: ...`, `whisper: ...`) with no forced preferred source (same rule for history turns!).
2. **Blind-Teacher Compact CoT Factory & Multi-Agent Data Synthesis**:
   - *Why compact*: A frontier teacher's long CoT overwhelms a 4B student (which loses track of long context).
   - *Blind teacher + strict gates*: The teacher reads the *exact* same input as the student (OOF ASR text, clean text, agent-written ear slips like `Toronto → to rôn tô`, renamed tools, spoken times) **plus a teacher-only style note** (English, brief — only what decides the next call; quote Vietnamese verbatim; write dates as `[phrase] = result`) — **and NEVER sees the gold call**. Every draft step passes deterministic **3-part gates** (Thinking grounded in heard words, Call equals gold, Ending matches task done, no answer leakage). On failure: **redraw blind with no hint, `≤ 6` draws**.
   - *Batch-by-batch coding-agent loop*: Between generation batches (`Batch 1 → Batch 2 → Batch 3...`), a **coding agent reads every failure, diagnoses what went wrong, and updates prompts/rules** so the next batch avoids repeating the mistake.
   - *3-Tier Multi-Agent Data Pipeline*:
     - **Tier 1**: Organizer tasks solved by compact CoT.
     - **Tier 2**: Hard steps routed to a separate long-CoT batch.
     - **Tier 3 (unseen apps)**: **4-role consensus** — *Author agent* (reference calls) + *Blind solver* (inferred calls) → *Judge agent* (compares plans) → *Audit agent* (replays & verifies in simulator); mismatches trigger repair & retry. Also injects **counter-examples**: newly installed apps that must **not** be called!
3. **Structured Per-Part Weighted SFT Loss & Hybrid-Attention LoRA (`sft_core.py`)**:
   - **Hybrid-attention LoRA (`full248` vs. `base128`)**: Because `Qwen3.5-4B` mixes full attention with linear-attention (Gated DeltaNet) layers, standard 7-projection LoRA (`base128`) misses 120 linear-attention pairs (`in_proj_qkv, in_proj_z, in_proj_a, in_proj_b, out_proj`). TrustedAI adapted all **`248`** pairs (`r=32, α=32, dropout=0.0, BF16, load_4bit=false, lr=2e-4 cosine, adamw_8bit, bs=1 × grad_accum=8 × 4×B300, 4 ep`) and asserted programmatically that every LoRA pair lives strictly inside `language_model`.
   - **Per-part weighted loss (`loss_mode: per_part`)**: Under uniform token-pooled CE, long `<think>` blocks drown out the 1-token `<tool_call>` decision and exact argument values. Using tokenizer character-offset mapping, every completion token is tagged (`think: 0.35`, `decide: 0.15`, `name: 0.15`, `args: 0.30` with `0.3 × key + 0.7 × value` per argument capped at `3.0 × mean_args`, `cont: 0.10`, `end: 0.05`, `syntax: 0.05`, `reply: 0.10`), computed via **chunked FP32 `token_nll` (`chunk=2048`)** to bound VRAM. Explicitly asserts **`loss_weights.think > 0`** ("a zero thinking loss lets the model drift back to its native thinking style").
   - Also built a **flat NumPy `RowStore`** (`~6 B/token` vs. `~58 B/token` for Python lists), **deterministic `(seed, epoch)` weighted sampling**, **hard vs. soft run fingerprinting** (`FINGERPRINT_HARD` blocks unsafe resumes; `FINGERPRINT_SOFT` allows changing `world`/`grad_accum`/`eval_every`), and **`last_complete_checkpoint`** (checks `trainer_state.json` + `optimizer.pt` + `scheduler.pt` + weights to skip mid-save killed checkpoints).
4. **Exact Rank-Concatenated LoRA Merge (`soup_lora.py`, `+2.56` Public)**:
   - Rather than picking one winner or mixing conflicting tiers into a single run, TrustedAI trained 3 specialized `r=32` adapters — **`R0` (`0.40`, longer reasoning on hard steps)**, **`E4` (`0.40`, compact speech-grounded reasoning)**, **`R1m` (`0.20`, unseen-tool generalization with replay)** — and merged them **exactly** in weight space without cross terms:
     $$B_{\text{cat}} = \bigl[w_1 s_1 B_1 \;\big|\; w_2 s_2 B_2 \;\big|\; w_3 s_3 B_3\bigr], \qquad A_{\text{cat}} = \begin{bmatrix} A_1 \\ A_2 \\ A_3 \end{bmatrix} \implies B_{\text{cat}} A_{\text{cat}} = \sum_{i=1}^{3} w_i s_i B_i A_i$$
     yielding a single `r=96, α=96` adapter folded into `Qwen3.5-4B` (**zero extra inference latency**). Naive separate averaging of $A$ and $B$ introduces spurious cross terms $B_i A_j$ ($i \neq j$).
5. **Runtime Determinism, Streaming Loop Cut & Team Git-Hook Handoff**:
   - **Cached vs. live Docker gap (`80.20` vs. `78.19`)**: Diffing cached transcripts against live Docker audio revealed `Gipformer` was deterministic while `Whisper` shifted occasional names under lower precision. Fix: **`whisper_precision: fp32`**, `torch.use_deterministic_algorithms(True)`, TF32 disabled, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `VLLM_USE_FLASHINFER_SAMPLER=0`, and build-time Dockerfile assertions rejecting unexpected weights or unmerged `adapter_config.json`.
   - **Streaming n-gram `LoopDetector` (`vllm_local.py`)**: Steps `llm_engine` per token and aborts on a repeated `(n, k, window)` n-gram *only while `</think>` has not yet closed*, draining unfinished requests cleanly before any subsequent `generate()`.
   - **Atomic 1-push experiment handoff (4 part-time teammates, `110` PRs / `1,680` commits in 21 days)**: Each experiment gets its own directory; Git stores only file paths + SHA-256 checksums; a **pre-push Git hook** uploads multi-GB data/checkpoints to S3 and **aborts the push on upload failure** so teammates never pull code whose artifacts are missing; pulling fetches the exact checksum-pinned version matching that commit.

### 3.2 Oldschool (#2, `77.75` Public / `71.37%` Final): Listen → Rewrite → Act + Budget Forcing

#### Experimental Results & SFT Scaling (Oldschool)

| Model | SFT Data (Trained Tokens) | ASR Front-End | `dev150` Gold | `dev150` ASR | `unseen` (377 Q) | Public LB |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `Gemma-4 E2B` | pool 1 (`2.0M`) | raw 1-best | `0.530*` | — | `0.595*` | `36` |
| `Qwen3.5-4B` | pool 1 (`2.0M`) | raw 1-best | `0.650*` | `0.443*` | `0.658*` | `46` |
| `Qwen3.5-4B` | pool 2 (`8.7M`, 35k) | `rewriter v1` | `0.717*` | `0.562*` | `0.752*` | `66` |
| `Nemotron-3-Nano-4B` | pool 2 (`35k`) | `rewriter v1` | `0.628*` | `0.487*` | `0.671*` | — |
| `Qwen3.5-4B` | pool 3 (`14.4M`, 59k) | `rew. v2 + spans` | `0.790` | `0.693` | `0.763` | `72` *(w/ rew. v1)* |
| `Qwen3.5-4B` | pool 4 (`17.5M`, 70k) | `rew. v2 + spans` | `0.763` | `0.647` | `0.790` | `75.27` |
| `Qwen3.5-9B` *(teacher cand.)* | pool 3 (`59k`) | `rew. v2 + spans` | `0.795` | `0.680` | `0.786` | `76` |
| **`Qwen3.5-4B` + budget forcing ★** | **pool 4 (`70k`)** | **`rew. v2 + spans`** | `0.758` | `0.658` | **`0.800`** | **`77.75`** |
| `Qwen3.5-4B`, short prompt † | pool 4 (`70k`) | `rew. v2 + spans` | — | — | `0.785` | `76.88` |

*(`*` = `mean@4` at `T=0.6`; `†` = not submitted. API teacher references on `dev150`: `Gemini 3.8 Flash` `79.30` baseline prompt → `93.27` tuned prompt gold text, `87.60` raw audio [`87.86` Pub]; `GPT-6 Luna` `91.70` gold / `69.49` ASR 5-best; `Claude Opus 5.5` `95.05` gold / `86.66` ASR 5-best.)*

- **Context-aware ASR rewriter (single biggest gain: `+14` Public, plus `+~2` from raw spans)**: `Gipformer 1.5` (`68M`) emits **8-nbest** transcripts (`19.80%` `gipformer-vi` → `17.65%` `1.5 base` → `10.30%` FT on train + synthetic TTS). A **`Qwen3.5-4B` LoRA rewriter** takes `8-nbest + current context` → clean transcript: `rewriter v1` (`15.8k` train) cut WER to **`7.80%`**; `rewriter v2` (`+` synthetic TTS) cut WER to **`6.79%`**. **Crucial trick**: keep **both** the rewritten transcript *and* appended **raw ASR spans** (`+~2` Public) so the downstream agent can recover when the rewriter over-corrects! Both LoRAs (rewriter + agent) share **one `Qwen3.5-4B` base** in VRAM.
- **Self-verifying synthetic data pipeline (`69.7k` verified replays, `DeepSeek Flash` / `GPT-6 Luna`)**: Generate persona + random state (real + invented apps) → multi-turn spoken request + gold calls → verify in simulator → blind teacher (`DeepSeek Flash` sees only request + context) runs **2 times** → keep **only if both runs match ground truth**! Also pass through `TTS → ASR` to produce noisy 8-nbest pairs for `rewriter v2`. Unseen-app accuracy climbed **`0.658 → 0.800`** across pools 1→4.
- **Inference-time budget forcing (`+2.48` Public, zero retraining)**: Truncate thinking once it hits a token cap and force the model to emit its action (`75.27 → 77.75`; `unseen` `0.790 → 0.800`).

---

## 4. Empirical Negative Results & What Failed

| Tested Hypothesis | Observed Outcome | Root Cause |
| :--- | :--- | :--- |
| **Scaling SFT further (`pool 4 → pool 5`, `17.5M → 22.3M` tokens)** (Oldschool) | Public LB **dropped `75.27 → 73.8`** | Lower-signal / noisy scaling additions diluted `pool 4` quality without improving unseen generalization. |
| **Sampling (`T=0.6`) or presence penalty at test time** (Oldschool) | Worse than greedy decoding | Strict exact-argument `state_hash` scoring punishes stochastic drift; greedy (`T=0`) won. |
| **Over-trimming system prompt (`2.1K` tokens)** (Oldschool) | Lost task rules; short-prompt variant scored `76.88` vs. `77.75` | Moderate tool-description shortening prevents context overflow, but aggressive cuts drop behavioral rules. |
| **Training agent directly on noised user requests** (Oldschool) | Did not help (unlike TrustedAI's dual-ASR + verified-CoT practice ground) | Without an auxiliary ASR stream and reasoning-grounded selection steps, raw noised single-transcript training hurt precision. |
| **BF16 / unpinned Whisper decoding in Docker** (TrustedAI) | **`78.19` live Docker vs. `80.20` cached transcripts** (`-2.01` gap!) | Subtle precision drift flipped rare proper names; required FP32 + deterministic algorithms + explicit decoding flags. |
| **Zero weight on `<think>` loss during SFT** (TrustedAI) | Blocked in `sft_core.py` | Setting `loss_weights.think = 0` lets the model drift back to verbose native thinking style and break compact reasoning budgets. |
| **Naive separate averaging of LoRA `A` and `B` matrices** (TrustedAI) | Injects spurious cross terms $B_i A_j$ | Use exact rank concatenation (`[w_i s_i B_i]`, `[A_i]`) before folding into base weights. |

---

## 5. Verified Primary Sources
- **Official Challenge**: [challenge.zalo.ai](https://challenge.zalo.ai/)
- **1st Place (TrustedAI — Nguyễn Chí Nguyện, Võ Hoàng Minh Trí, Nguyễn Trung Hậu, Lê Văn Duy)**: [GitHub (`UnternAI/ZAIC2026-LifeMate`)](https://github.com/UnternAI/ZAIC2026-LifeMate) · [Hugging Face Rank-96 LoRA](https://huggingface.co/UnternAI/Qwen3.5-4B-LifeMate-t3m-LoRA) · [Gipformer v3 ONNX](https://huggingface.co/UnternAI/gipformer-v3-vi-zac2026) · [Whisper large-v3-turbo FT](https://huggingface.co/UnternAI/whisper-large-v3-turbo-LifeMate) · Official Poster (`LifeMate_TrustedAI.pdf`) · Team Solution Writeup
- **2nd Place (Oldschool / ProPTIT Club — Đặng Phương Nam et al.)**: Official Poster (`LifeMate_Oldschool.pdf`, *"Listen, Rewrite, Act: a 4B On-Device Voice Agent"*)
