# Agentic Harness Engineering, Tool-Use Agents & Asymmetric Abstention — Universal Recipes

Transferable, cross-competition systems and post-training patterns for autonomous LLM/VLM agents operating over messy structured data, external retrieval/RAG APIs, or noisy spoken inputs under fixed wall-clock, VRAM, and parameter caps.

---

## 1. The Fixed-Budget Agent Optimization Law

When serving an offline agent over $N$ tasks inside a fixed wall-clock budget $T_{\text{budget}}$ (total cap minus model loading minus safety reserve):

$$J(h, g) = \mathbb{E}_q\!\Bigl[s\bigl(g(\tau^{(1)}, \dots, \tau^{(n_q)})\bigr)\Bigr] \quad \text{s.t.} \quad \sum_q \sum_{k \le n_q} L(\tau^{(k)}) \le R \cdot T_{\text{budget}} \implies \bar{n} \approx \frac{R \, T_{\text{budget}}}{N \, \bar{L}}$$

Every engineering change must explicitly improve at least one of three levers:
1. **Per-attempt accuracy $p$ and conciseness $\bar{L}$** (lossless data preprocessing, clean tools/sandbox, exact token budgets). *Never shrink $\bar{L}$ at the cost of $p$* (e.g., over-clipping tool outputs causes extra re-fetch turns and lowers accuracy).
2. **Effective wall-clock throughput $R$** (tokens/sec including prefill, tool execution, and idle tails) — buys more parallel attempts $\bar{n}$.
3. **Selection & abstention rule $g$** — turns independent attempts into high-precision answers or calibrated abstentions.

**Stronger Unmodified Base > Fine-Tuning a Weaker Base**: Under tight parameter caps (`≤ 15B`) and short timelines on unseen schemas/layouts, first benchmark the strongest eligible base model unmodified inside a clean harness. SFT on a weaker base often overfits *when to abstain* rather than unseen data layouts, and forces retraining after every tool-schema edit; RFT/self-training on a model's own correct answers stalls once train accuracy is `~90%` and remaining errors involve concepts absent from train.

---

## 2. Lossless Structural Preprocessing & Disk Catalogs

For agents querying heterogeneous, messy files (spreadsheets, CSVs, SQLite, multi-sheet workbooks):
- **Never bake domain/business counting rules into preprocessing code**: Hard-coded label mappings and split-specific heuristics collapse on unseen test entities and shifted rulebooks. Let preprocessing *only* normalize structure and expose **lossless side-by-side views** written once per entity (concurrently while the inference engine loads weights!):
  - **Provenance columns**: `__source_file`, `__source_sheet` when stacking homogeneous sheets.
  - **Quarantine, never delete**: Move repeated headers, footers, and embedded subtotal/summary rows into a sibling `__excluded` table (prevents silent `2×` double-counting while staying auditable).
  - **Side-by-side typed columns**: Keep raw text alongside parsed `__number`, `__unit`, `__date` (inferring missing year from sheet/file name), `__filled` (forward-filled blank continuation rows), `__base` (canonical spelling), and boolean duplicate flags (flag instead of dropping).
- **Compact Disk Catalog + Measured Structure Card**: Emit a concise `catalog.md` / context card per entity shown to every attempt, explicitly declaring:
  1. **Row granularity & repeated-total cardinality**: State whether a table is one row per *line item* vs. per *order/transaction*, and tag **which numeric columns repeat an order-level total on every line** (prevents catastrophic `SUM` double-counting).
  2. **Low-cardinality distinct values**: Enumerate exact distinct values of status/category columns upfront before the first tool call (optionally run a single per-entity LLM label-alignment pass against the task rulebook and cache the mapping into the catalog).
  3. **Known anomalies & coverage**: Count of excluded summary rows, inferred date ranges, and missing-data notes ("no data ≠ zero").

---

## 3. Sandboxed Execution, Silent-Bug Hygiene & Prefix-Cache Loops

1. **Minimal Persistent Stateful Toolset (MCP + Unprivileged Sandbox)**:
   - Prefer **one persistent stateful code kernel** (per attempt, inside an unprivileged sandbox like `bubblewrap` with input mounted read-only and `--network none`) plus a **typed `submit_answer` tool** over bloated 10+ tool menus (audit tool-call telemetry: unused tools waste prompt tokens on every turn).
   - Persistence lets compact (`7B–12B`) models load large tables once and iterate cheaply rather than re-parsing files every step.
   - **Fix silent bugs where the model cannot see them**: Agents rarely recover completely from tool/runtime errors (post-error solve rates stay `~10+` points lower). Add **four explicit resource fences**:
     - Per-call wall-clock timeout (alarm → hard kill).
     - Process address-space limit (`RLIMIT_AS`) for runaway in-memory joins — **plus** separate allocator `memory_limit` and thread cap for embedded analytical engines (e.g., DuckDB crashes under `RLIMIT_AS` alone!).
     - Outer **RSS watchdog** covering the entire kernel process tree.
     - **Temporary-directory size cap** (a single runaway SQL spill can write `> 100 GB` and crash the container disk!).
   - **Inclusive date-string midnight bug**: In dataframe engines, `timestamp <= "YYYY-MM-DD"` compares against `00:00:00` of the final day and silently drops all subsequent same-day rows. Normalize or intercept inclusive date-only upper bounds to `< next_day` inside the sandbox, and offload relative calendar/duration arithmetic to a deterministic Python resolver rather than mental LLM math.
   - **Avoid aggressive tool-output & rule truncation**: Audit what fraction of tool/rule calls hit your character or item cap; if `> 10–20%` are truncated, raise the cap (e.g., `12k–20k` chars) rather than forcing blind retries.
   - **Whole-unit fallback testing**: Contain every preprocessing transformation per table/sheet with explicit schema casting (watch mixed `True`/`False`/blank columns turning into text in Parquet so `.sum()` concatenates strings!). **Always test error fallbacks with the entire entity failing**, not just one bad file inside a working entity.
2. **Prefix-Cache-Friendly Agent Loop & Real Token Counting**:
   - **Count tokens with the model's actual `tokenizer.json`**, never a `4 bytes/token` heuristic (non-English/diacritic scripts and numeric tables tokenize much denser and silently overrun context).
   - **Cache-friendly context compaction**: Do **not** strip tool definitions from the compaction prompt — dropping the first few thousand tokens mutates the prompt prefix and drops KV cache hits toward `0%`. Keep the identical tool schema list with **`tool_choice: none`**, and inject a pre-compaction developer message telling the agent to save its current state.
   - **Host-RAM hierarchical KV cache**: When many concurrent long-context sessions exceed GPU KV-cache VRAM, enable host-RAM KV offloading (`HiCache` / equivalent) so returning sessions reload prefixes instead of recomputing prefill.
   - **Headless trimming**: Remove interactive-only tools (user prompts, resource browsers) for unattended batch agents.
   - **Streaming n-gram loop detection (guarded by `</think>`)**: Monitor emitted token IDs incrementally and abort only when a repeated n-gram occurs $k$ times inside window $W$ **before** the reasoning delimiter closes; drain unfinished engine requests cleanly after any abort.

---

## 4. Serving Throughput, Quantization Screening & Determinism

1. **Profile Decode GEMMs on Exact Target GPU Architecture**:
   - On modern consumer/datacenter GPUs, FP8 GEMMs dominate decode (`~50%` of GPU time) with short-wide shapes (`M` = active sequences, `N, K` in thousands). Benchmark `cuBLAS` `torch._scaled_mm` (unit scales + single fused outer $s_x s_w^\top$ multiply if native row-wise scale mode is slow) against default CUTLASS/Marlin kernels — expect `20–30%` free decode throughput with mathematically identical outputs.
2. **Hybrid Recurrent / Linear-Attention State Precision**:
   - Never downcast recurrent states (e.g., Gated DeltaNet / SSM / linear-attention hidden states) to `bf16` without ablation — keep recurrent state in **`FP32`** to avoid multi-point accuracy drift.
3. **Cheap Greedy Flip-Rate Quantization Proxy**:
   - Before committing a multi-hour run to an aggressive quantization (e.g., `FP4` / `NVFP4` vs. `FP8`), measure the **greedy answer flip rate** against `BF16` on a small fixed probe set; reject schemes with elevated flip rates immediately.
4. **Function-Preserving Speculative Drafter Initialization**:
   - When adding architectural modules (e.g., grouped dynamic depthwise convs or bilinear transition selectors) onto a pretrained block-diffusion/speculative drafter, initialize new modules as **exact no-ops** (identity conv kernel $k_0 = [1, 0, \dots]$, zero dynamic projection, zero successor codebook) so $f(\cdot; \theta_0) \equiv f_{\text{base}}(\cdot)$ at step 0. Train in stages strictly on **train-split traces**: (1) freeze backbone, train new modules only at high LR (`~5e-4`), (2) unfreeze all at low LR (`~5e-5`), (3) continue at lower LR (`~3e-5`) with a new data order.
5. **Selective Per-Attempt Sampling & Deterministic Container Parity**:
   - Keep auxiliary/single-pass calls greedy (`T=0`) and inject per-attempt sampling parameters + fixed seeds (including seeding any speculative draft sampler) **only** on voting rollouts.
   - Always test the frozen offline Docker image end-to-end on raw inputs and diff intermediate outputs against cached runs. Pin base-image digests, exact dependency constraints, `PYTHONHASHSEED=0`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `torch.use_deterministic_algorithms(True)`, TF32 off for sensitive float decoders, deterministic sampling flags, and Dockerfile build-time checks verifying no stray weights or unmerged adapter files remain.

---

## 5. Anytime SPRT Voting, Coverage-First Scheduling & Disagreement Auditing

Under symmetric-penalty scoring (`+1` correct, `0` abstain, `-1` wrong), expected value is $2p_i - 1$, so the optimal rule is **$\text{answer} \iff p_i > 0.5$**. If independent attempts have accuracy $p$ and two wrong attempts collide on the same wrong answer with probability $\kappa$:

$$\Pr(\text{correct} \mid \text{2 agree}) = \frac{p^2}{p^2 + (1 - p)^2 \kappa}$$

```python
from collections import Counter
import math


def should_stop_sprt(votes: list[str], min_votes: int = 2, lead_margin: int = 2, max_attempts: int = 8) -> bool:
    """Stop once the leader reaches `min_votes` and leads every rival by `lead_margin` (or hits `max_attempts`)."""
    valid = [v for v in votes if v is not None]
    if len(votes) >= max_attempts or not valid:
        return len(votes) >= max_attempts
    top = Counter(valid).most_common(2)
    leader_cnt = top[0][1]
    runner_cnt = top[1][1] if len(top) > 1 else 0
    return leader_cnt >= min_votes and (leader_cnt - runner_cnt) >= lead_margin


def select_anytime_answer(votes: list[str], total_attempts_run: int, lone_attempt_cap: int = 3):
    """Return leader if >=2 votes with no tie; allow a lone answer only if <= lone_attempt_cap ran; else abstain."""
    valid = [v for v in votes if v is not None]
    if not valid:
        return None
    top = Counter(valid).most_common(2)
    leader_val, leader_cnt = top[0]
    runner_cnt = top[1][1] if len(top) > 1 else 0
    if leader_cnt >= 2 and leader_cnt > runner_cnt:
        return leader_val
    if leader_cnt == 1 and runner_cnt == 0 and total_attempts_run <= lone_attempt_cap:
        return leader_val
    return None


def estimate_rerun_sd(n_questions: int, n_one_answered: int, n_both_differ: int, p_one_right: float = 0.5) -> float:
    """Upper/expected std of PA_1 - PA_2 between two independent stochastic runs (d_i in {-2,-1,0,1,2})."""
    return math.sqrt(n_one_answered * 1.0 + n_both_differ * (4.0 * p_one_right)) / max(1, n_questions)
```

- **Blind tie-break > arbiter LLM**: When 2 passes disagree, run a **3rd independent blind pass** (`2-of-3` vote, else abstain). An arbiter that reads both conflicting drafts loses independence and tends to side sycophantically with one draft.
- **Coverage-first anytime scheduling**: Give **every** question attempt `1` before any gets attempt `2` (and cap at e.g. `4` during the first two-thirds of the budget before giving any a `5th`, routing the final third to ties/uncertain/narrow-lead items cheapest first). **Rewrite the submission file after every finished attempt** so an early deadline never yields a blank submission. Also monitor first-attempt length: short runs are far higher accuracy than sprawling runs, so prioritize confirming long attempts.
- **Disagreement as a label-free debugging signal**: When two attempts agree on a *wrong* answer, a structural data trap has driven $\kappa \to 1$ — more votes cannot fix it. Conversely, inspecting **where independent attempts disagree on unlabeled/public data** exposes structural traps (hidden totals, copied totals, ambiguous statuses) with **zero ground-truth labels**!

---

## 6. Multimodal RAG & `(+1, -1, 0)` Refusal Post-Training

When abstention is learned via model weights rather than (or alongside) multi-pass voting:
1. **Model-Relative Self-Answerability**: Run the *current* retrieval + answering pipeline on train and judge against ground truth. Label failed queries `"unanswerable"` (`"I don't know"`) — answerability depends on what *this* pipeline can actually solve, not an oracle.
2. **SFT vs. DPO vs. GRPO for Refusal Calibration**:
   - **Naive SFT on raw GT + IDK** often yields negative penalized accuracy. Two working upgrades:
     - **On-policy self-consistent SFT**: For correctly answered examples, supervise on the **model's own verified generated answer** (optionally plus judge-verified paraphrases) instead of raw GT so SFT learns abstention rather than fighting style mismatch — and **explicitly sweep the refusal-data ratio** on validation.
     - **DPO & GRPO**: Build DPO pairs `(correct > IDK)` on answerable and `(IDK > hallucinated)` on unanswerable (tends to be **more conservative**, higher missing rate); or train **GRPO** directly with the exact metric reward `r = +k` (correct), `0` (IDK), `-1` (wrong) (tends to be **more proactive**, lower missing rate). Their complementary conservatism ensembles well via **semantic equivalence clustering**.
   - **Domain-level abstention blocking**: If no checkpoint achieves positive expected score on a specific category/domain under `(+1, -1, 0)`, abstain that entire domain deterministically.
   - **Watch strict auto-judge vs. human-eval shift**: When an online auto-judge filters top teams for final human re-scoring (flipping false negatives back to `+1`), calibrate local validation to the auto-judge *but* avoid extreme over-refusal — overly strict auto-judges hide huge positive upside for slightly bolder calibrated models.
   - **Beware checkpoint-subset overfitting**: Exhaustively searching per-domain checkpoint subsets on small validation sets (`N < 1,000`) produces massive fake CV gains that fail online; prefer simple, low-DOF selection.
3. **Multimodal Retrieval Hygiene**:
   - **Raw whole-image embedding lookup** on cluttered egocentric/in-the-wild photos against clean studio/wiki index images frequently *hurts* QA. Bridge the domain gap via: (a) open-vocabulary object grounding/cropping before image retrieval, (b) **discarding retrieved image pixels** and injecting only their associated structured metadata, (c) **verbalizing structured `attribute: value` pairs** into standalone sentences and reranking with a cross-encoder text reranker, and (d) **SFT-distilled multimodal query rewriting** (using teacher rewrites whose retrieved context *actually produced a correct answer*; note "cheated" GT-conditioned rewrites and RL on query rewriting fail to overcome missing student entity knowledge!).
   - In single-model unified serving (when dynamic LoRA swapping is unsupported), train **one multi-task LoRA** across `query_gen + listwise_rerank ([x, xx, ...]) + QA`, sample multiple diverse queries at `T=0.8` (keeping `T=0` everywhere else), and test **1-step prior dialogue context** against full history before paying multi-turn context costs.

---

## 7. Compact CoT Factories, Per-Part SFT Loss & Exact LoRA Merging

When a compact (`2B–8B`) tool-using agent must handle noisy inputs (e.g., dual ASR) and **training data has only gold calls, no CoT**:

1. **Late "Fusion-in-Thought" vs. Early Rewriting**:
   - An upfront transcript fixer decides **too early** — ambiguous entities/terms often resolve only *after* a tool call returns contacts, records, or context. Pass **one transcript when two complementary ASRs agree** (after normalized Levenshtein alignment + coverage check), and **both raw labelled transcripts when they disagree** (or pair an N-best context rewriter with **appended raw spans** so the agent can recover from over-correction).
   - Inject synthetic ear-slips (proper names, foreign words, numbers, tones) and **renamed tools** + **new-app counter-examples** (installed apps that must *not* be called) during training.
2. **Blind-Teacher Compact CoT Factory**:
   - Long frontier-teacher CoTs overwhelm `≤ 4B` students. Keep teacher notes strictly brief and enforce a **blind teacher** (sees *only* what the student sees, **never the gold call**).
   - Gate every generated step deterministically: (a) thinking grounded strictly in visible inputs/observations (no leakage), (b) emitted tool call matches gold, (c) termination matches task completion. On failure, **redraw blind with no hint** (e.g., `≤ 6` draws).
   - **Batch-by-batch coding-agent refinement**: Between synthesis batches, have a coding agent inspect every failed example and patch the generator prompts/rules before launching the next batch.
   - For synthetic unseen-tool sessions, use **multi-agent consensus** (`Author` + `Blind Solver` → `Judge` → `Simulator Audit` + counter-examples) or **2× independent blind-teacher agreement** against simulator ground truth.
3. **Hybrid-Attention LoRA Targets & Per-Part Weighted SFT Loss**:
   - On hybrid Transformer + linear-attention/SSM architectures, include **linear-attention projections** (`in_proj_qkv, in_proj_z, in_proj_a, in_proj_b, out_proj`) alongside standard attention/MLP projections — and programmatically assert exact LoRA pair count and module scope (excluding frozen vision encoders).
   - **Per-part weighted loss**: Under uniform token-pooled CE, long `<think>` spans drown out the single `<tool_call>` decision token and exact argument values. Tag completion tokens via tokenizer character offsets into semantic parts (`think`, `decide`, `name`, `args` = `0.3·key + 0.7·value` capped at `max_arg_factor × mean_args`, `cont`, `end`, `syntax`, `reply`), compute **chunked FP32 NLL** to avoid VRAM spikes, and **keep `weight(think) > 0`** (zero weight lets the model drift back to verbose native thinking!).
   - Use **inference-time budget forcing** (truncating `<think>` at a fixed cap and forcing the action token) as a zero-retraining latency/accuracy booster, and **greedy decoding (`T=0`)** when exact final-state hashing scores zero on single-value drift.
4. **Exact Rank-Concatenated LoRA Merge (Zero Cross Terms, Zero Extra Latency)**:
   - Train conflicting data tiers separately (e.g., compact CoT, long hard-case CoT, unseen-tool replay) as rank-$r$ LoRAs, then merge them **exactly** before folding into the base model. Never average $A$ and $B$ separately (which injects spurious $B_i A_j$ cross terms for $i \neq j$):

```python
def exact_lora_soup(members: dict[str, dict], weights: dict[str, float]) -> tuple[dict, int]:
    """Exact linear combination sum_i w_i * s_i * B_i @ A_i via block concatenation (zero cross terms).

    members[name] = {"r": int, "scale": float (alpha/r), "mods": {mod: {"A": Tensor, "B": Tensor}}}
    Note: set output adapter_config r = lora_alpha = total_rank so PEFT applies scale 1.0.
    """
    import torch

    names = list(members)
    if set(weights) != set(names):
        raise ValueError("weights keys must match member names exactly")
    mods = set(members[names[0]]["mods"])
    for n in names[1:]:
        if set(members[n]["mods"]) != mods:
            raise ValueError(f"member {n} targets different modules")
    merged = {}
    for m in sorted(mods):
        B_cat = torch.cat(
            [members[n]["mods"][m]["B"].float() * (members[n]["scale"] * weights[n]) for n in names],
            dim=1,
        ).contiguous()
        A_cat = torch.cat([members[n]["mods"][m]["A"].float() for n in names], dim=0).contiguous()
        merged[m] = (B_cat, A_cat)
    total_rank = sum(int(members[n]["r"]) for n in names)
    return merged, total_rank
```
