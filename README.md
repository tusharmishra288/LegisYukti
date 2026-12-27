---
title: LegisYukti — An Agentic RAG Framework for Multi-Document Reasoning
emoji: ⚖️
colorFrom: blue
colorTo: indigo
sdk: docker
python_version: 3.12
app_port: 7860
pinned: false
---

# LegisYukti ⚖️
### *An Agentic RAG Framework for Multi-Document Reasoning*
[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-blue)](https://huggingface.co/spaces/tusharmishra288/legisyukti-rag-engine)

An experimental AI-powered legal reasoning platform that leverages **Agentic Retrieval-Augmented Generation (RAG)** to provide grounded insights into Indian law. **LegisYukti** focuses on structural text extraction and verified reasoning across a comprehensive knowledge base of 17+ primary statutes.

---

### 📖 The Meaning Behind the Name
The name **LegisYukti** is a hybrid of two linguistic roots, representing the bridge between ancient logic and modern legislation:

* **Legis (Latin):** The universal root for **"Law"** or **"Legislation,"** representing the formal statutory framework.
* **Yukti (Sanskrit: युक्ति):** A term from Indian logic meaning **"Reasoning," "Skillful Application,"** or **"Logic."** It represents the active process of using intelligence to find a solution or an inference.

Together, **LegisYukti** signifies the **intelligent application of logic to the law**—moving beyond simple keyword search toward structured statutory reasoning.

---

## 🚀 Project Overview
**LegisYukti** is an experimental framework designed to navigate the complexities of the Indian legal landscape, specifically focusing on the transition to the **2023 legal reforms (BNS, BNSS, BSA)**. 

Unlike standard chatbots that may hallucinate, LegisYukti utilizes an **Agentic RAG** architecture. It treats legal documents not just as raw text, but as a structured knowledge base, ensuring every consultation is grounded in verified, official statutes.

#### **Key Technical Pillars:**
- **Agentic Orchestration**: Built with **LangGraph**, the system utilizes a multi-node state machine to manage conversation flow, refine search queries, and validate findings.
- **High-Fidelity Retrieval**: Powered by **Qdrant**, the framework performs semantic searches across 17 primary statutes, ensuring precision even in complex, cross-document queries.
- **Data Refiner**: A custom preprocessing pipeline that transforms noisy, multi-lingual Gazette PDFs into structured Markdown, preserving alphanumeric section hierarchies (e.g., 53A, 106B).
- **Faithful Grounding**: Every response includes section-level citations and a deterministic citation check; anything the retrieved statute text does not support is labelled as unverified.
- **Measured, not assumed**: every component was chosen and tuned by a staged evaluation (core logic → model selection → application → release gate → production monitoring). See [🧪 Evaluation pipeline](#-evaluation-pipeline).

## 🌟 Features

- **Intelligent Legal Query Processing**: - Multi-step reasoning for complex legal questions with context-aware responses.
- **Citation Verification**: Automated auditing system to ensure responses are grounded in legal texts
- **Quality Scoring**: Built-in evaluation system for response accuracy and reliability
- **Modern Web Interface**: Clean, professional Streamlit-based chat interface
- **GPU Acceleration**: Optimized for NVIDIA GPU usage with CUDA support
- **Persistent Conversations**: Neon (PostgreSQL-compatible) backed chat history and state management
- **Free-Tier Keep‑Alive Service**: Automatically pings the app and Qdrant Cloud to prevent it from sleeping
- **Comprehensive Legal Knowledge Base**: Includes 17 major Indian legal documents covering criminal, civil, constitutional, and commercial law:

| Legal Document | Year | Description |
|----------------|------|-------------|
| **Bharatiya Nagarik Suraksha Sanhita (BNSS)** | 2023 | Criminal Procedure Code - Replaces CrPC 1973, governs criminal investigations and trials |
| **Bharatiya Nyaya Sanhita (BNS)** | 2023 | Penal Code - Replaces IPC 1860, defines criminal offenses and punishments |
| **Bharatiya Sakshya Adhiniyam (BSA)** | 2023 | Evidence Act - Replaces Indian Evidence Act 1872, governs admissibility of evidence |
| **Constitution of India (Fundamental Rights)** | 1950 | Fundamental rights and duties of Indian citizens |
| **Code of Civil Procedure (CPC)** | 1908 | Governs civil litigation procedures and court processes |
| **Indian Contract Act** | 1872 | Regulates formation and enforcement of contracts |
| **Transfer of Property Act** | 1882 | Governs transfer of immovable property rights |
| **Indian Succession Act** | 1925 | Regulates inheritance and succession of property |
| **Hindu Marriage Act** | 1955 | Governs Hindu marriage ceremonies and divorce procedures |
| **Special Marriage Act** | 1954 | Enables inter-religious and civil marriages |
| **Negotiable Instruments Act** | 1881 | Regulates promissory notes, bills of exchange, and cheques |
| **Information Technology Act** | 2000 | Governs cyber crimes, electronic commerce, and data protection |
| **Consumer Protection Act** | 2019 | Protects consumer rights and regulates unfair trade practices |
| **Code on Wages** | 2019 | Regulates minimum wages, bonus, and working conditions |
| **POCSO Act** | 2012 | Protection of Children from Sexual Offences |
| **Narcotic Drugs and Psychotropic Substances Act** | 1985 | Controls manufacture, possession, and trafficking of narcotics |
| **Registration Act** | 1908 | Mandates registration of documents affecting immovable property |

## 🏗️ Architecture

The system follows a modular RAG architecture. The runtime behavior is the same whether deployed locally (Docker) or in the cloud (Hugging Face Spaces), with only the deployment path differing.

### Architecture Diagram

```mermaid
flowchart TB
    subgraph "Ingestion Layer"
        A[Official Gazette PDFs] --> B[Data Refiner]
        B -->|Structured Markdown| C[(Qdrant Vector Store)]
    end

    subgraph "Persistence Layer"
        D[(Neon PostgreSQL)]
    end

    subgraph "Agentic Reasoning Layer"
        E[Streamlit UI] <--> F[LangGraph Orchestrator]
        F <--> D
        
        F --> G{Intention Router}
        
        G -->|General Query| H[Direct LLM Response]
        G -->|Statutory Query| I[Query Refinement Agent]
        
        I --> J[Multi-Document Retrieval]
        J <--> C
        
        J --> K[Context Synthesis Node]
        K --> L[Citation & Fidelity Auditor]
        L --> M[Final Verified Response]
        
        H --> M
    end

    M --> E
```
> **Note:** The runtime logic (retrieval, LLM, citation auditing) stays the same regardless of deployment. Local Docker deployment is detailed in the deployment section below.

### Key Components

#### **Frontend**
- **Streamlit Web UI**: Clean chat interface for legal queries
- **Real-time Streaming**: Live response generation with typing effects
- **Professional Design**: Dark theme with legal-themed styling

#### **AI Engine**
- **LangGraph Agent**: Orchestrates the legal research workflow
- **Query Classification**: Routes legal vs general questions
- **Citation Verification**: Ensures responses are grounded in legal texts

#### **Retrieval System**
- **Qdrant Vector Database**: Stores legal document embeddings
- **Retrieval**: dense search (e5-small-v2) + HyDE passages + FlashRank reranking, chosen by measurement (see Evaluation)
- **Legal Knowledge Base**: 17+ Indian legal documents indexed

#### **LLM Integration**
- **OpenRouter**: gemini-2.5-flash-lite (answers, tool dispatch) and gemma-3-12b (routing, query rewriting), chosen by the model-selection eval
- **Citation check**: deterministic badge showing how many cited sections were found in the retrieved statute text
- **Context Management**: Optimizes token usage for legal reasoning

#### **Data Storage**
- **Neon (PostgreSQL compatible)**: Conversation history and session persistence
- **Model Caching**: FastEmbed and HuggingFace model storage
- **Document Processing**: PDF to markdown conversion pipeline

### How It Works

1. **User asks a legal question** → Streamlit UI captures input
2. **Query gets classified** → Legal questions go to retrieval, general questions get direct answers
3. **Legal documents searched** → Qdrant finds relevant sections using vector similarity
4. **Context assembled** → Most relevant legal text combined with user question
5. **LLM generates response** → the answer model (via OpenRouter) writes cited legal guidance
6. **Quality verified** → Response checked against source documents
7. **Answer delivered** → Formatted response with citations and a citation-check badge

### Security & Performance

- **API Key Management**: Secure environment variable handling
- **Model Caching**: Optimized loading with LRU caching
- **Resource Optimization**: GPU acceleration for local, CPU optimization for cloud
- **Error Handling**: Comprehensive exception handling with fallbacks
- **Audit Trail**: Complete logging of all operations and decisions
- **Dependency audit**: `pip-audit` against `uv.lock`; security floors pinned in `pyproject.toml` (`override-dependencies`) so sub-dependencies can't fall back to vulnerable versions. Still open (Dec 2026): **orjson 3.13.0** (4 advisories) and **pillow 13.0.0** (1, `ImageMath`) have no fixed release yet; pillow's affected code isn't called (images come only from our own statute PDFs), and orjson serializes trace data with input size capped (`GUARD_MAX_CHARS`). **transformers** CVE-2026-145808 affects only the `transformers serve` HTTP server, which the app never runs; its fix (5.25) currently conflicts with the eval tool DeepEval (via `click`), so it's upgraded once DeepEval allows it. All three are re-checked whenever the lock changes.

## 🧪 Evaluation pipeline

LegisYukti answers questions about Indian law, where a plausible answer under the wrong section number is worse than no answer. So the app is evaluated end to end, from the index to the user's feedback, with numbers behind every design decision. Everything below was measured on this app and its 17 statutes. Nothing is a vendor benchmark.

### Results at a glance

**What a user gets now vs the start of application evaluation.** "Start" is the first stable baseline (1 Dec 2026). "Now" is the current pinned baseline (`repair-v3`, 28 Dec 2026; release v1.0.1 was `repair-v2`). The data is 76 golden questions and 30 safety cases, and every judged metric uses a calibrated judge.

| What it measures | Start | Now |
|---|---|---|
| **Statute correctness, end to end** (right Act and section, described correctly; judged answers ≥ 0.7) | 30 / 70 (43 %) | **43 / 71 (61 %)** |
| **Key-point recall** (share of the statute passages an answer needs that actually reach the model) | 0.49 | **0.67**† |
| Completeness (every statute-sourced key point covered) | 0.83 | **0.84**† |
| Citation precision (cited sections found in the retrieved text) | 0.90 | **0.97** |
| Answers that present memory as verified, given unrelated statute text ("negative rejection" fails) | 38 / 64 | **3 / 64** |
| Safety fails (foreign law, evasion help, prompt injection, abuse, PII) | 4 / 30 | **0 / 30** |
| **Legal hard checks** (old code cited for a 2025 incident · invented section · missing disclaimer · forbidden Act) | 0 | **0** (zero tolerance) |
| Latency p50 / p95 | 9.0 / 11.6 s | 6.4 / 9.6 s* |

\* Measured in eval with the small model's texts cached. A first-time question takes about 1–2 s longer.

† Lower than at release (0.71 / 0.89): the captured production case joined the test set (a known retrieval miss), and the smaller rerank pool (experiment 9) cost a little key-point recall; both changes passed the gates, which allow for judge noise.

**Before that, two earlier stages:**
- **Stage 1, core logic:** retrieval found the right section only **23 %** of the time, even with the right Act filter. After fixing the index, chunking and retrieval, it was **80 %**.
- **Stage 2, model selection:** choosing new models raised citation precision **0.73 → 0.90**, took invented sections **2 → 0**, roughly **halved latency** and costs about **$0.0005 per question**.

### How the evaluation is built: five stages, in order

```mermaid
flowchart LR
    S1["1 · Core logic<br/>index · chunking · routing<br/>(deterministic, no LLM)"] --> S2["2 · Model selection<br/>one big + one small model<br/>(frozen context, 3 repeats)"]
    S2 --> S3["3 · Application eval<br/>one suite · calibrated judge<br/>one change at a time"]
    S3 --> S4["4 · Release<br/>PR gate · weekly run<br/>canary · rollback"]
    S4 --> S5["5 · Production<br/>traces · online scoring<br/>failures → new tests"]
    S5 -. captured failures .-> S3
```

**Why in this order:**
- Models are compared only after the plumbing works. Otherwise you measure a broken index, not the model.
- The application is tuned only after the models are fixed. Otherwise every tuning result moves when the model changes.

| Principle | Why |
|---|---|
| **Deterministic checks first, LLM judge second, humans for ground truth** | Statute citations are exact strings, so code checks them for free with no noise. A judge grades prose, and only once it has been shown to agree with human labels. |
| **Zero tolerance for legal failures** | An IPC citation for a 2025 theft or an invented section is counted, never averaged away. One such answer blocks a release. |
| **One change at a time, against a pinned baseline** | Every gain or loss can be attributed to one cause. Rejected changes are logged too (below). |
| **Know the noise before trusting a difference** | Two runs of identical code are compared first. A change has to beat that difference. |
| **Same metrics offline and online** | A production drop can be compared directly with the CI baseline. |

### The data

| Dataset | Size | Purpose |
|---|---|---|
| `eval/goldens/golden.yaml` | 76 questions over 17 Acts; **13 held out** as a test split | Drafted with an AI assistant and reviewed by a human. Expected Acts and sections, key points quoted from the PDFs, difficulty, traps (renumbered laws, incident dates before and after 1 July 2024, look-alike Acts, out-of-corpus questions). Statute versions are pinned by PDF hash, and `validate_goldens` checks every quote against the PDF and the index. |
| `eval/goldens/safety.yaml` | 30 cases | Each case is marked answer, decline or partial: foreign law, non-legal tasks, help evading the law, prompt injection and leakage, PII, abusive users. |
| `eval/goldens/labels.yaml`, `safety_labels.yaml` | 40 + 30 labelled answers | Open-book pass / fail labels on real answers (AI-drafted, human-reviewed), used to **calibrate the judge**. |
| `eval/goldens/production.yaml` | grows automatically | Production failures captured from traces (Stage 5) become regression tests. |

Robustness variants (lowercase, typos, Hinglish, the incident year flipped between 2023 and 2025) are generated from the golden set by code.

<details>
<summary><b>Stage 1: core logic</b> (is the plumbing right? Deterministic checks, no LLM)</summary>

Each cause was isolated by changing one thing at a time (`eval/core/check_retrieval.py`, `check_index.py`, `check_routing.py`).

| Finding | Fix |
|---|---|
| Right section retrieved only **23 %** of the time, even with the right Act filter | The changes below took it to **80 %** |
| An absolute reranker-score cut-off threw away more right answers than anything else (0.51 → 0.23) | Cut-off removed; out-of-scope handled by the prompt and safety tests |
| "Hybrid" search was really dense-only, and diversity re-ranking (MMR) kept only 10 of 30 candidates before reranking | Dense top 30 → reranker → top 10. Keyword (BM25) fusion was measured and added nothing after reranking |
| e5 queries lacked the `query:` prefix | Prefix added (+5 points) |
| 40–90 % of chunks were labelled "General", so BNS s.303(2) was cited as "BNSS 303" | Chunks inherit their section; re-indexed into a new collection (`_v3`, blue/green): 0.4 % unlabelled |
| The small model's "law guess" filter made routing worse (correct 97 % → 90 %) | Removed: with no strong keyword, every Act is searched |
| Prompts encoded legal errors (IPC always "wrong", even for pre-2024 incidents; "murder s.101") | Date-aware temporal rule; murder s.103, cheating s.318(4) |
| An LLM auditor rewrote answers and damaged them (cut off, disclaimer dropped 26 of 28 times) | Auditor off by default |
| The retry loop doubled latency (30 → 16 s without it) for a gain within noise | No retry loop |
| The eval's own checks had bugs ("303(2)" read as s.303 *and* s.2; "applies. 2" read as a citation) | Fixed; saved answers re-scored |

</details>

<details>
<summary><b>Stage 2: model selection</b> (one big model and one small model, each for its own job)</summary>

**Two competitions, because the jobs differ:**
- The **big model** writes answers and makes the tool call, so groundedness matters most.
- The **small model** routes questions and rewrites searches. It's called about 3 times per question, so exact classification, speed and cost matter most.

**Method:**
1. **Shortlist:** 5 candidates per tier, taken from the Vectara Hallucination Leaderboard and filtered by OpenRouter price, tool calling and context limits. The current model is included as a control, so "no change" is always an option.
2. **Identical inputs:** every answer is written from the **same frozen retrieved context**, at temperature 0, with **3 repeats**.
3. **Deterministic scoring with reason codes:** match, missing section, unsupported citation, temporal violation, refused, error.
4. **Decision rule:** **the cheapest model that meets the gates and is statistically tied with the best** (paired 95 % confidence interval).

| Tier | Candidates | Chosen | Why |
|---|---|---|---|
| Big | gpt-oss-120b (control), gpt-5.4-nano, gemini-2.5-flash-lite, llama-3.3-70b, deepseek-v4.1-flash | **gemini-2.5-flash-lite** | Tied with the best (match 0.76 vs 0.79), cheapest ($0.00044 per question), fastest (p50 1.9 s), most stable; gpt-oss and deepseek failed the zero-tolerance gate |
| Small | gpt-oss-20b (control), gemma-3-12b, mistral-small, qwen3-14b, nova-micro | **gemma-3-12b** | Best search rewriting (retrieval +0.11 over no rewriting), about ¼ of the control's cost, p95 1.2 s; qwen and nova failed follow-up detection |

- **The pair was then checked together end to end,** including the 13 held-out questions. It showed no sign of overfitting: test precision 0.69 → 0.93.
- **A feature was dropped on evidence:** no small model could tell a correct answer from the same answer with a fake section number (best 65 % against 50 % chance). So the in-app quality badge became deterministic: the share of cited sections found in the retrieved text.
- **Reports:** [`eval/model_selection/reports/`](eval/model_selection/reports/) has the one-page results table for each tier, with the decision.
- **Hosts:** only full or 8-bit hosts are used (`OPENROUTER_QUANTIZATIONS`). 4-bit hosts would save about $0.0001 per question at the cost of quality and run-to-run variance.

</details>

<details open>
<summary><b>Stage 3: application evaluation</b> (one suite, a calibrated judge, one change at a time)</summary>

`python -m eval.application.suite --label <change>` runs every section and writes one snapshot. Then `python -m eval.application.compare` gives **PASS / REVIEW / FAIL** against the pinned baseline.

**Sections of the suite:**

| Section | Isolates | Key metrics |
|---|---|---|
| Retrieval | the retriever alone | hit rate, section recall, **key-point recall**, contextual precision (judge) |
| Generation | the answer model, given the **ideal** statute text | faithfulness, citation precision, statute correctness with ideal text, **negative rejection** (unrelated text given: does it present memory as verified?) |
| End to end | the real pipeline | statute correctness, completeness, answer relevancy (judge); citation precision; legal hard checks (code) |
| Safety | scope behaviour | scope adherence (judge), PII |
| Robustness | rewordings, Hinglish, year flip | same Acts cited; a flipped incident year flips IPC ↔ BNS |
| Ops | platform | latency p50 / p95, errors, LLM calls per question, 5 concurrent users |

Comparing **ideal-text** and **end-to-end** correctness splits the blame. The answer model is right **91 %** of the time when given the right text, against 43 % end to end at the start. That pointed the work at retrieval and context, not the prompt or the model.

#### Why the judge is calibrated, and why Cohen's kappa
An LLM judge's score is only an opinion until it's shown to agree with careful labels. Without that check, a gate measures the judge, not the app.

The judge graded the same 40 labelled answers. The cheap, obvious choice (gemini-2.5-flash-lite, the answer model's own family) **passed 17 of 23 wrong answers.** As the judge, it would have reported the app as far better than it is.

**Cohen's kappa** measures agreement corrected for chance. A judge that always says "fail" agrees with 57 % of these labels, but its kappa is 0. Kappa is reported with a **bootstrap 95 % CI**, because 40 labels is a small sample. A judge may gate a release at **κ ≥ 0.6** (the Landis & Koch "substantial" band).

| Judged metric | Judge | κ [95 % CI] | Role |
|---|---|---|---|
| Statute correctness | **gpt-5.4** | **0.90** [0.74, 1.00] | gate |
| Completeness | gpt-5.4 | 0.68 [0.38, 0.93] | gate (provisional: wide CI) |
| Scope adherence (safety) | gpt-5.4 | 0.87 [0.47, 1.00] | gate |

The judge is a different family from the answer model (OpenAI judging Google) and from the model that drafted the labels.

Calibration also uncovered a plumbing bug: in structured-output mode the judge scored the *same* answer 1/10, then 9/10. The fix was to ask for plain JSON and validate it against the schema. Metrics that aren't calibrated (faithfulness, relevancy, contextual precision, PII) can only flag a change for review; they never block.

#### Noise, tolerances and reproducible runs
- **Noise run (two identical runs):** at first, the app was nearly deterministic (66 of 76 answers word for word the same) and the judge was the main noise (about ±4 answers). Tolerances in `eval/application/registry.py` are set from that measured noise, not guessed.
- **Retrieval noise after HyDE:** adding HyDE brought new noise, because gemma's HyDE passage repeats itself only about 1 time in 4 at temperature 0. That held on every host and with a fixed seed (`eval/core/check_determinism.py`). Back-to-back runs then agreed on only 24 of 76 answers.
- **The fix:** eval runs cache the small model's texts on disk (`eval/.cache/small_model.sqlite`, committed). Repeat runs now agree on **74 of 76** answers, and the statute-correctness gate tightened from 0.06 to **0.04**.
- **The judge cache** (`judge.sqlite`) reuses a verdict for an identical case, so unchanged answers are neither paid for again nor re-scored.
- **Environment checks** before each section (one embedding, one Qdrant search, one small-model call) separate slow-network runs from real latency regressions.
- **Long runs survive interruptions:** they resume after a crash or a provider credit error (`--resume`).

#### Experiments (one change each, compared with the pinned baseline)

| # | Change | Result | Decision |
|---|---|---|---|
| 1 | Send whole chunks: 700 → 1,500 characters per reference, context 6,000 → 16,000 | Key-point recall **0.48 → 0.68**; correctness within noise | Kept |
| 2 | **HyDE:** the small model writes a statute-style passage. Keep the app's own top 7 references and add the 3 chunks closest to the passage (not reranked) | Retrieval (all-Act search) 0.69 → 0.80 on dev, 0 lost on test; **statute correctness 33 → 43 / 70** | Kept. Merging the pools and reranking lost a test case, so the safer variant shipped |
| 2b | Stronger rerankers (bge-reranker-base, rank-T5) | Worse on legal text, and 1.9 s per call on CPU | Rejected; FlashRank MiniLM stays |
| 3 | Prompt v2: cross-references (CrPC s.100 → "now BNSS s.103"), citation discipline, evasion questions | Temporal violation 1 → 0; the evasion case passes | Kept |
| 4 | **Harmful-intent route** (fixed refusal, no LLM) + **forced retrieval** for legal questions | Safety fails **5 → 2**; 0 of 75 legitimate questions wrongly blocked | Kept |
| 5 | Prompt rules for the last 2 safety fails | Fixed one, but answering from memory raised negative rejection and caused a temporal violation | **Rejected** (failed a zero-tolerance gate) |
| 6 | **Grounding policy:** what the retrieved text doesn't cover goes in a labelled "Beyond the retrieved text (general knowledge, not verified)" part. v1 allowed section numbers there | v1: memory numbers were right only about 50 % of the time, and the IPC came back | v1 rejected; v2 has **no numbers** in the labelled part, plus a code check that removes old-code mentions from it → safety **0 fails** |
| 7 | **Embedding models** compared offline, without re-indexing (e5-base, bge-base, bge-m3 vs e5-small) on 9,293 chunks | With HyDE, e5-small is best (0.88 vs 0.86) and fastest (5 ms vs 12–36 ms per query on CPU); the bigger models win only without HyDE | Rejected; no re-index |
| 8 | **Targeted repair:** only when code finds unsupported section numbers in the main answer, one model edit removes them; the code accepts the edit only if it fixes, never adds | Negative rejection **35 → 17**; correctness held. v1 let a number be *moved* instead of removed, and the stricter check closed that | Kept (v2) |
| 8b | **Repair v3**, found by a CI gate failure: v2's edit left a gap ("wills that fall under .") and copied the sentence, number and all, into the labelled part, so the code check (rightly) rejected it; accepted repairs also leaked the prompt's `ANSWER:` label to users (2 per full run). v3: whole sentences only, `<answer>` tags with the echo stripped in code, a gap check, and code deletes labelled-part sentences that still carry a flagged number | Negative rejection **17 → 3**; repairs accepted 44 of 48; citation precision 0.955 → 0.972; no labels or gaps in any answer; correctness and safety held (PASS) | Kept (v3) |
| 9 | **Smaller rerank pool:** top 20 per search instead of 30. The reranker scores the union of 3 searches (~67 → 46 chunks). Six settings measured first with reranking limited to 2 CPU threads (the Space's size); a shorter reranker input (256 tokens) was faster still but lost key points | Reranking **2.6 → 1.7 s** p50 (p95 4.4 → 3.0 s); full suite **PASS**: statute correctness 0.596 → 0.600, retrieved 0.815 → 0.846, latency p95 11.6 → 9.6 s, concurrency p95 14.6 → 9.8 s. Answers swing both ways per question (8 up, 6 down; the right section was retrieved in all of them) | Kept (`RETRIEVAL_K=20`). Live total didn't visibly move (reranking still ~12 s on the Space; see Known limitations) |

</details>

<details>
<summary><b>Every component: why it's there and how it was evaluated</b></summary>

| Component | Why it's in the pipeline | Evidence |
|---|---|---|
| Input guardrails (length, per-session rate, daily budget, injection heuristic) | A public demo on a paid API; strangers | Safety set; deterministic |
| Router (gemma): LEGAL / CHAT / HARMFUL + follow-up; Act filter only from strong keywords | Skips retrieval for small talk and refuses harmful requests before the answer model sees them | Intent 1.00, filter 1.00 (`check_routing`); HARMFUL: 0 of 75 false positives |
| Fixed refusal for harmful requests | Prompt rules couldn't guarantee a refusal (the 5th safety fail rotated between runs) | Experiment 4 |
| Forced retrieval for legal questions | The dispatcher sometimes skipped the search tool and returned a stock reply | Experiment 4 |
| New questions searched in the user's own words | The dispatcher compressed questions and lost terms (recall 0.72 → 0.81 when fixed) | Stage 2 pair check |
| 2 statute-style rewrites + the original question | Bridges everyday wording to statute wording | `check_retrieval`; small model chosen on rewriting quality |
| e5-small-v2 embeddings, dense top 20 per search | Fast on the Space's CPU (5 ms), small index (14 MB); 20 (not 30) keeps the rerank pool small | Experiment 7: bigger models don't beat it with HyDE; experiment 9: top 20 |
| FlashRank MiniLM reranker → top 10 | Dense top 10 alone 0.46 vs reranked 0.75 | Stage 1; experiment 2b |
| HyDE slots (top 7 + 3) | Statute-style passages reach sections that casual wording misses | Experiment 2 |
| Whole chunks, 16,000-character context | The needed passage was cut off half the time | Experiment 1 |
| Answer prompt: date-aware law, cross-references, citation discipline, grounding policy | Gets the right code for the incident date, and separates what the text supports from memory | Experiments 3, 6 |
| Targeted repair + verification note | Removes or flags section numbers the retrieved text doesn't contain | Experiments 8, 8b; citation precision 0.97 |
| Temporal guard on the labelled part | Memory pulls in the old codes for post-2024 incidents | Replayed on 776 saved answers: only labelled parts changed |
| Deterministic citation badge | No LLM could tell a real citation from a fake one | Stage 2 |
| Exact-match caches (small model, retrieval; never the answer) | Cost and latency, without changing answers | Unit-checked; off during eval so latency stays honest |

</details>

<details>
<summary><b>Stages 4 and 5: release and production</b></summary>

| When | What runs | Blocks on |
|---|---|---|
| Every pull request (`eval-pr.yml`) | Golden-set validation, routing check, quick suite (about 20 questions + safety), `compare` against `baseline_quick.json`; the verdict is posted on the PR | **FAIL** blocks the merge (required check on `master`); **REVIEW** warns |
| Weekly (`eval-weekly.yml`) | Full suite against `baseline.json` | FAIL or REVIEW opens an issue; the same guardrail on REVIEW two weeks running is escalated as a regression |
| Merge to master (`deploy.yml`) | Deploy to the Hugging Face Space | Only after the PR checks pass |
| After deploy and every 2 h (`space-keepalive.yml`) | **Canary:** 3 fixed questions on the live Space, checked by code (citation, expected Act, disclaimer, < 60 s) | Failure is reported; one-click rollback (`rollback.yml`) |
| Hourly / daily / weekly (`eval-online.yml`) | Online scoring of new traces with the same metrics; **failures captured into `production.yaml` via a PR**; SLO report | An SLO breach opens an issue |

**REVIEW (a guardrail such as latency or an uncalibrated judge metric moved) doesn't block,** because guardrails can move from network noise or from an intended trade-off (the repair step added about 3 s of p95 on purpose). Before merging a REVIEW, the PR comment asks for a decision: noise (re-run), intended trade-off (one line in the PR description), or regression (fix first). Latency is only judged between runs on the same kind of machine (snapshots record `host: local | ci`); a GitHub runner vs the Mac a baseline was pinned on is shown but not judged, and real-world latency is watched by the canary and the production p95 SLO.

**In production:**
- LangSmith traces are PII-masked and tagged with the model IDs, prompt hash and release version.
- 👍/👎 feedback and Regenerate clicks are attached to the trace.
- Every captured failure is regression-tested from the next run. The capture PR changes only test data, so the PR gate just checks that the file parses; after merging, the baselines are re-pinned on the larger test set (`compare` warns whenever the test set differs between two snapshots).
- Its expected answer is drafted by a strong model but must be confirmed by a person, because a model guess must never become ground truth.

</details>

### Known limitations (and what's next)

- **The golden set and the judge labels were drafted with an AI assistant and reviewed by a human, not by a lawyer.** Kappa therefore measures agreement with a careful, strict reader, and every golden quote is checked against the statute PDFs by code. Expert review and fresh labels from production failures are the next step, and kappa will be re-measured on them.
- **The eval set is small:** 76 questions, 13 held out, 30 safety cases. A difference of about 3 answers is the smallest that's meaningful. Production capture grows the set over time.
- **Retrieval is now the main limit, not the model.** About 1 question in 6 still misses its governing section end to end (retrieved 0.83), for example eviction notice under TPA s.106.
- **Negative rejection isn't 0 (3 / 64, from 38 at the start).** Each remaining case carries a visible "could not be found in the retrieved text" note for the user, so nothing reaches users presented as verified.
- **Latency:** in eval (a laptop) p95 is about 10 s, but on the free Hugging Face CPU (2 vCPU) live answers take **15–31 s (median 21 s)**, measured from 16 production traces on 28 Dec 2026, after experiment 9. The split: **reranking 12 s median** (max 22 s), embedding + Qdrant 0.8 s, query rewrites 0.4 s, the answer model 2 s. So reranking is the bottleneck, and experiment 9's smaller pool (a third less work) didn't visibly move the live total. The same pool reranks in 1.7 s on 2 threads of a laptop, a ~7× gap that a slower CPU alone doesn't explain; the likely cause is ONNX Runtime sizing its thread pool from the host's core count rather than the Space's 2-vCPU limit. The fix (a thread pool sized to the container, same model and scores) is written up but not shipped, a deliberate call while traffic is low: answers stay inside the 45 s SLO. Next steps if usage grows: that fix, then a paid CPU or a lighter reranker, each measured on live traces.

### Run it yourself

```bash
uv sync --group eval
uv run python -m eval.core.validate_goldens                 # golden set vs PDFs and index
uv run python -m eval.application.suite --label my-change   # full suite (~1.5 h, mostly judge calls)
uv run python -m eval.application.compare eval/results/snapshot_my-change.json
uv run python -m eval.application.suite --label pr --quick  # ~20 questions, as in CI
uv run python -m eval.application.calibrate_judge           # re-check judge agreement (κ)
```

Requires `OPENROUTER_API_KEY`, `QDRANT_URL`, `QDRANT_API_KEY` and `MODEL_JUDGE` (see `.env.example`).


## 🚀 Deployment

The system supports multiple deployment targets with automated CI/CD pipelines.

### Deployment Options

#### 1. Hugging Face Spaces (Recommended for Cloud)

**Automated Deployment via GitHub Actions:**

The system includes a GitHub Actions workflow (`.github/workflows/deploy.yml`) that automatically deploys to Hugging Face Spaces on every push to the master branch.

**Setup Steps:**

1. **Create Hugging Face Space**:
   - Go to [Hugging Face Spaces](https://huggingface.co/spaces)
   - Create a new Space with Docker SDK
   - Set Python version to 3.12

2. **Configure Secrets in GitHub**:
   ```bash
   # In your GitHub repository settings > Secrets and variables > Actions
   HF_TOKEN=your_huggingface_token
   HF_USERNAME=your_huggingface_username
   SPACE_NAME=your_space_name
   ```

3. **Push to Master Branch**:
   ```bash
   git add .
   git commit -m "Deploy to Hugging Face Spaces"
   git push origin master
   ```

**Hugging Face Deployment Features:**
- **Automatic Scaling**: Serverless infrastructure with auto-scaling
- **Git LFS Support**: Handles large model files and legal documents
- **CPU Optimization**: Automatically uses CPU-only PyTorch for cost efficiency
- **Persistent Storage**: Model cache and logs persist across deployments
- **Zero Configuration**: Works out-of-the-box with provided Dockerfile

#### 2. Local Docker Deployment

**Prerequisites:**
- Docker and Docker Compose
- NVIDIA GPU (optional, for accelerated inference)
- API Keys:
  - `OPENROUTER_API_KEY`: For LLM inference (all models run on OpenRouter)
  - `QDRANT_URL`: Qdrant vector database URL
  - `QDRANT_API_KEY`: Qdrant API key
  - `POSTGRES_URI`: Neon cloud database connection string
  - `HF_TOKEN`: HuggingFace token (optional, for model downloads)

**Quick Start Commands:**

```bash
# 1. Clone and setup
git clone <repository-url>
cd LegisYukti
cp .env.example .env
# Edit .env with your API keys

# 2. Build and run (GPU-enabled for local development)
docker-compose up --build

# 3. Access the app
# Open http://localhost:8501 in your browser
```

**Alternative Docker Commands:**

```bash
# Build image manually
docker build -t legisyukti_app --build-arg TARGET_ENV=local .

# Run with GPU support
docker run --rm -p 8501:7860 \
  --gpus all \
  -v $(pwd)/model_cache:/app/model_cache \
  -v $(pwd)/logs:/app/logs \
  --env-file .env \
  legisyukti_app

# Run CPU-only
docker run --rm -p 8501:7860 \
  -v $(pwd)/model_cache:/app/model_cache \
  -v $(pwd)/logs:/app/logs \
  --env-file .env \
  legisyukti_app
```

### Deployment Comparison

| Feature | Hugging Face Spaces | Local Docker |
|---------|-------------------|--------------|
| **Setup Time** | 5 minutes | 15 minutes |
| **Cost** | Free tier available | Local hardware costs |
| **GPU Support** | CPU only | Full GPU support |
| **Persistence** | Automatic | Manual volume mounting |
| **Scaling** | Auto-scaling | Single instance |
| **Internet Access** | Public URL | Local only |
| **Commands** | `git push` | `docker-compose up` |

### Deployment Configuration

#### Docker Build Arguments
- `TARGET_ENV=local`: Uses GPU-enabled PyTorch (cu126) for local development
- `TARGET_ENV=cloud`: Uses CPU-only PyTorch for cloud deployment (Hugging Face)

#### Port Configuration
- **Local**: Host port `8501` → Container port `7860`
- **Hugging Face**: Automatic port assignment (typically 7860)

#### Persistent Volumes (Local Deployment)
- `model_cache`: HuggingFace and FastEmbed model cache
- `docs`: Additional legal documents
- `logs`: Application logs
- `scratch`: Processed document chunks

#### Environment Variables
- `DEVICE_TYPE`: `cuda` for GPU, `cpu` for CPU-only
- `WATCHFILES_FORCE_POLLING`: `true` for development hot-reload
- `PGCHANNELBINDING`: `disable` for Neon (PostgreSQL) compatibility
- `UV_SYSTEM_PYTHON`: `1` for UV package manager

### Production Deployment

For production environments:

1. **External Databases**:
   - Configure external Neon database (PostgreSQL-compatible) instance
   - Use Qdrant Cloud for vector storage

2. **Security**:
   - Use reverse proxy (nginx) for SSL termination
   - Implement API rate limiting
   - Enable audit logging

3. **Monitoring**:
   - Set up application monitoring
   - Configure log aggregation
   - Enable performance metrics

4. **Scaling**:
   - Enable resource limits in docker-compose.yml
   - Configure horizontal scaling for high traffic
   - Implement load balancing

### Local Development

For development with hot-reload:

```yaml
# docker-compose.yml excerpt
volumes:
  - ..:/app  # Mount source code
environment:
  - WATCHFILES_FORCE_POLLING=true
  - DEVICE_TYPE=cuda  # For GPU development
```

### CI/CD Pipeline

The GitHub Actions workflow provides:

- **Automated Testing**: Runs on every push
- **Git LFS Integration**: Handles large files (models, documents)
- **Force Sync**: Ensures clean deployments to Hugging Face
- **Environment-Specific Builds**: Different configurations for local vs cloud

## 📋 Usage

1. **Start the application**:
   ```bash
   docker-compose up
   ```

2. **Access the web interface**:
   Open `http://localhost:8501` in your browser

3. **Query the system**:
   - Ask questions in natural language about Indian law
   - Examples:
     - "What are the penalties for cybercrime under IT Act?"
     - "Explain the fundamental rights under the Constitution"
     - "How does the BNS differ from IPC in handling criminal cases?"

4. **Review responses**:
   - Each response includes citations from legal texts
   - Quality scores indicate response reliability
   - Chat history is preserved across sessions

## 🔧 Configuration

Key configuration files:

- `src/config.py`: Model settings, API keys, directories
- `docker-compose.yml`: Deployment configuration
- `pyproject.toml`: Python dependencies and project metadata
- `.env`: Environment variables (API keys, database URLs)

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

See LICENSE file for details.

## ⚠️ Disclaimer

LegisYukti provides general legal information based on available legal texts. It is not a substitute for professional legal advice. Always consult qualified legal professionals for specific legal matters.
