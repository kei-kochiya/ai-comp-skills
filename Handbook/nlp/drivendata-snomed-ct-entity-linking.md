# DrivenData — SNOMED CT Entity Linking Challenge Post-Mortem

> **Competition**: [SNOMED CT Entity Linking Challenge](https://www.drivendata.org/competitions/258/competition-snomed-ct/) *(DrivenData; completed Mar 2024)*  
> **Platform**: DrivenData  
> **Participation & Prize**: **`553` joined** · `350+` submissions · **`$25,000`** prize pool  
> **Track**: Clinical NER + Large-Ontology Entity Linking (`~200k` concepts), Macro-Concept Character IoU & Small-`N` Dictionary vs. Encoder vs. LLM Showdown  
> **Dataset**: **`204` MIMIC-IV clinical discharge notes** containing **`>50,000`** character-span annotations mapped to **`~200,000`** SNOMED CT International RF2 (`20230531` Challenge Edition) concepts under `3` target hierarchies: **`Body structure`**, **`Findings`**, and **`Procedure`**.  
> **Evaluation Metric**: **Class Macro-Averaged Character IoU** (macro over concepts, **not** micro over spans!). Because rare concepts carry equal weight to ultra-frequent terms, evaluation is **strongly sensitive to document count** and rewards long-tail concept coverage + exact character-boundary fidelity.

---

## 1. Official Final Leaderboard (`drivendataorg/snomed-ct-entity-linking`)

| Rank | Team *(Affiliation)* | Public IoU | Private IoU ↑ | Hardware & Train Time | Paradigm |
| :---: | :--- | :---: | :---: | :--- | :--- |
| 🥇 **1st** | **`KIRIs`** *(KI Research Institute)* | **`0.4452`** | **`0.4202`** | **CPU-only** (`~6.5 min` train, `5` docs/min) | **Pure Dictionary + Ontology + Rule-Based** *(zero ML/DL!)* |
| 🥈 **2nd** | **`SNOBERT`** | `0.4447` | `0.4194` | `4× A100 40GB` (`~30 min` + `24 h` MLM; `~1 min` infer) | **6× `BiomedBERT-Large` BIO NER** → frozen **`SapBERT`** cosine top-1 + static dict |
| 🥉 **3rd** | **`MITEL-UNIUD`** *(Univ. of Udine)* | `0.4065` | `0.3777` | `1× RTX A6000` (`~6 h` train; `~40 min` / `54` notes) | **2× `Mistral-7B-Instruct` LoRA NER** (`100` & `500` tok) → **FAISS top-10** → `Mistral-7B` LoRA classifier (vLLM) |

*(Classic "right tool for the metric" showdown: under **macro-concept IoU** over `~200k` concepts and only `204` training notes, a `6.5`-minute CPU ontology-expanded dictionary beat both a 6-model BiomedBERT+SapBERT pipeline and a dual Mistral-7B LoRA pipeline!)*

---

## 2. Dataset Forensics & Annotation-Noise Fixes

1. **Shifted `<br>` annotation spans**: Both #2 (`SNOBERT`: **`~100–200` shifted spans across `8–10` notes**, manually fixed in Label Studio → **`+~0.002` overall IoU!**) and #3 (`MITEL-UNIUD`: `~150` whitespace/punctuation/misaligned spans) discovered byte-offset bugs in `train_annotations.csv`.
2. **Unannotated note sections**: Medication sections (`['medications on admission:', '___ on admission:', 'discharge medications:']`) were systematically **unannotated** — #2 explicitly excluded them from BIO NER training so they would not generate false negatives.
3. **Section-conditioned ambiguity**: Clinical abbreviations/mentions (e.g., `procedure` vs. `finding`) are heavily disambiguated by the enclosing discharge-note **section header** (e.g., `Physical Exam` vs. `Major Surgical or Invasive Procedure`).
4. **Macro-concept evaluation bias**: Because every concept present in the evaluation split has weight `1 / |C|`, adding `1,000` exact rare-concept synonyms from external ontologies matters far more than slightly improving accuracy on the top-20 frequent spans.

---

## 3. Three Contrasting Podium Architectures

### 3.1 `KIRIs` (#1, `0.4202` Priv): Section-Aware Ontology Dictionary (`6.5 min` CPU!)
- Built **two dictionaries** (**case-sensitive** and **case-insensitive**) keyed by **`(section_header, mention_text) → concept_id`**, plus fallback `"wild card"` (any-section) entries.
- **6 knowledge sources merged**:
  1. Training annotations, filtered by **empirical TP vs. FP counts** per key to prune ambiguous keys/wildcards.
  2. Official SNOMED CT RF2 names & synonyms.
  3. **OHDSI / Athena OMOP vocabularies** (`CONCEPT.csv`, `CONCEPT_RELATIONSHIP.csv` — pulling ICD, READ, and other mapped synonyms into SNOMED CT!).
  4. **Public medical abbreviations** (`imantsm/medical_abbreviations`) whose expansion exactly matches a SNOMED CT name/synonym.
  5. **SNOMED `"Is A"` relation term extensions** (pairs where a child name adds `1` non-stopword to a parent name) + simple linguistic rules & multi-word permutations.
  6. **Section-type gating**: Learned which SNOMED semantic tag (`procedure`, `finding`, `body structure`) is permitted in each clinical section to prevent false positives from newly added ontology synonyms.
- **Overlap & post-processing**: Prefer **longer mentions** and **section-specific keys over wildcards**; then refine/expand annotations to **more specific concepts using SNOMED CT attribute relations**.

### 3.2 `SNOBERT` (#2, `0.4194` Priv): `BiomedBERT-Large` MLM + Frozen `SapBERT`
- **Stage 1 (NER)**: `6`-model ensemble of `BiomedNLP-BiomedBERT-large-uncased-abstract` (including `420k`-step MIMIC-IV domain MLM variants) in **7-class BIO** (`B/I-{find,proc,body}, O`), trained across a **4-fold note split (`51` notes/fold)** + `4` full-data models (`100–120` ep, varied `class_weights`).
  - *MLM ablation*: `BiomedBERT-large` `4`-GPU ep72 (`0.4257` IoU) → **MLM-pretrained ep74 (`0.4302` IoU)**; `BiomedBERT-base` MLM gave **`+0.005`**.
- **Stage 2 (Entity Linking)**: **Frozen `SapBERT-from-PubMedBERT-fulltext-mean-token`** — precomputed **mean-pooled embeddings across all synonyms** for each of `~200k` SNOMED IDs; linked via **cosine top-1 argmax**, combined with **static training-span majority dictionary (`most_common_concept.pkl`)**.
  - *SapBERT on GT `Body structure` spans*: Top-1 **`~0.62`**, Top-5 **`~0.75`**.

### 3.3 `MITEL-UNIUD` (#3, `0.3777` Priv): Dual-Chunk `Mistral-7B` LoRA + FAISS + LLM Classifier
- **Stage 1 (NER)**: Two LoRA `Mistral-7B-Instruct-v0.2` models inserting inline `<t>...</t>` tags over **`100`-token** and **`500`-token** note chunks (merging overlaps by **keeping the longer span**).
- **Stage 2 (Retrieval + Rerank)**: `FAISS` index (`all-MiniLM-L12-v2`) over SNOMED synonyms **augmented with `(term, code)` pairs from training annotations** → **Recall@20 jumped from `0.65` (SNOMED only) to `0.90` (`+0.25`!)**. A LoRA `Mistral-7B` classifier (vLLM) picked from top-`10` candidates `{term, section, context}` or emitted **`-1` to reject**.
- **Post-processing**: Mined `Remove` (frequent false positives/stopwords) and `Add` (consistently missed terms) lists from training data. *(Baseline plain dict: `0.3619` Pub / `0.32` Priv.)*

---

## 4. Empirical Negative Results & What Failed

| Tested Hypothesis | Observed Outcome | Root Cause |
| :--- | :--- | :--- |
| **LLM-based solution & LLM dictionary augmentation** (`KIRIs`, #1) | Worse than conservative ontology dictionary | Uncontrolled synonym expansion floods false positives and hurts precision on macro-concept IoU. |
| **Expected-IoU mathematical key pruning** (`KIRIs`, #1) | Worse than simple **empirical TP vs. FP** counts | With only `204` notes, analytical rare-concept IoU deltas have high variance. |
| **3rd-stage `MedCPT` reranker over SapBERT Top-5** (`SNOBERT`, #2) | Promising (`+~0.03` on GT `Body` spans), **dropped from final** | 3-stage pipeline complexity made end-to-end IoU tracking and maintenance fragile before deadline. |
| **Long input chunks & list-only generation for LLM NER** (`MITEL-UNIUD`, #3) | Accuracy dropped on long chunks; list-only had low precision | Generative LLMs drift/hallucinate spans over long clinical notes; even `<t>...</t>` sometimes failed to copy source text verbatim (requiring regeneration). |

---

## 5. Verified Primary Sources
- **Official Challenge, Blog & Winners Repo**: [DrivenData #258](https://www.drivendata.org/competitions/258/competition-snomed-ct/) · [Winner Blog](https://drivendata.co/blog/snomed-ct-entity-linking-challenge-winners) · [GitHub (`drivendataorg/snomed-ct-entity-linking`)](https://github.com/drivendataorg/snomed-ct-entity-linking) *(1st–3rd place code, READMEs, and official Winner Documentation PDFs)*
