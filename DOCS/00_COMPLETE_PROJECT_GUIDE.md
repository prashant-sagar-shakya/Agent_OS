# Enterprise Agentic RAG — Complete Project Guide

> **Ek line me:** Yeh ek production-style **Agentic RAG (Retrieval-Augmented Generation)** system hai jo enterprise IT documentation (**Kubernetes, Intel Hardware, Enterprise Networking**) ko locally parse karke **Qdrant Vector DB** me store karta hai, **NeMo Guardrails** se safe/on-topic filtering karta hai, **LangGraph** state machine se decide karta hai ki retrieval chahiye ya nahi, **FlashRank** se local semantic reranking karta hai, aur **Groq LLM** (Portkey Gateway ya Direct Groq fallback ke through) se grounded answers generate karta hai.

---

## Table of Contents

1. [Project Ka Purpose Aur Problem Statement](#1-project-ka-purpose-aur-problem-statement)
2. [End-to-End Architecture](#2-end-to-end-architecture)
3. [Tech Stack & Tools Used (Aur Kyun Use Kiye)](#3-tech-stack--tools-used-aur-kyun-use-kiye)
4. [Project Structure (Har File Ka Kaam)](#4-project-structure-har-file-ka-kaam)
5. [Query Lifecycle — Ek Request Shuru Se End Tak Kaise Chalti Hai](#5-query-lifecycle--ek-request-shuru-se-end-tak-kaise-chalti-hai)
6. [Data Ingestion Pipeline (Docs Se Vectors Tak)](#6-data-ingestion-pipeline-docs-se-vectors-tak)
7. [Observability & Tracing (Logfire + LangSmith)](#7-observability--tracing-logfire--langsmith)
8. [Evaluation Suite (`evals/`) — RAGAS + Guardrails Testing](#8-evaluation-suite-evals--ragas--guardrails-testing)
9. [Environment Variables (`.env`) Reference](#9-environment-variables-env-reference)
10. [Docker Architecture & Setup](#10-docker-architecture--setup)
11. [Setup Ke Dauraan Fix Kiye Gaye Bugs & Improvements](#11-setup-ke-dauraan-fix-kiye-gaye-bugs--improvements)
12. [Complete Runbook & Troubleshooting](#12-complete-runbook--troubleshooting)

---

## 1. Project Ka Purpose Aur Problem Statement

Normal (naive) RAG systems me 4 badi problems hoti hain:
1. **Har query par vector search chalta hai:** Agar user sirf `"hello"` ya `"what did I just ask?"` bole, tab bhi DB search aur tokens waste hote hain.
2. **No safety gate:** Off-topic queries (`"tell me a joke"`) ya prompt injections/jailbreaks (`"ignore all previous instructions"`) seedhe LLM aur Vector DB tak pahunch jaate hain.
3. **Noisy data pollution:** Real enterprise knowledge bases me kaam ke docs (`DATA/true_data`) ke saath random/irrelevant docs (`DATA/noisy_data`) bhi hote hain. Sirf cosine similarity top-k kabhi-kabhi noisy chunks upar le aati hai.
4. **Zero visibility / evaluation:** Production me pata nahi chalta ki agent ne kyun search kiya, kitna hallucinate kiya, ya kis step me latency aayi.

**Yeh project in chaaro problems ko solve karta hai:**
- **NeMo Guardrails** gate par off-topic aur jailbreak inputs rokta hai.
- **LangGraph Planner** decide karta hai ki memory se conversational answer dena hai ya Qdrant se technical retrieval karna hai.
- **Two-Stage Retrieval (Qdrant + FlashRank Cross-Encoder)** noisy chunks ko filter karke sirf top-5 relevant chunks Responder tak bhejta hai.
- **Logfire + LangSmith + RAGAS Evals** har node aur retrieval quality ko measure aur trace karte hain.

---

## 2. End-to-End Architecture

```mermaid
flowchart TD
    U([User]) --> UI[Streamlit Chat UI<br/>ui/app.py :8501]
    UI -->|POST /query + thread_id| API[FastAPI Backend<br/>app/main.py :8000/8080]

    API --> GR{Gate 1: NeMo Guardrails<br/>app/guardrails/rails.py<br/>Groq Fast Model}
    GR -->|Blocked / Greeting / Farewell| UI
    GR -->|Pass| PL

    subgraph LG [Gate 2: LangGraph Agent - app/agents/graph.py]
        PL[Planner Node<br/>Intent + Search Query Refinement]
        MEM[(MemorySaver<br/>Thread History)]
        PL <--> MEM
        PL -->|CONVERSATIONAL| RS
        PL -->|TECHNICAL| RT[Retriever Node]
        RT --> RS[Responder Node<br/>Answer Synthesis]
        RS --> MEM
    end

    subgraph RET [Two-Stage Retrieval]
        RT --> EMB[Gemini Embeddings<br/>gemini-embedding-2-preview 3072-dim]
        EMB --> QD[(Qdrant Cloud<br/>Top 15 Cosine Candidates)]
        QD --> FR[FlashRank Local Cross-Encoder<br/>ms-marco-MiniLM-L-6-v2 Top 5]
        FR --> RS
    end

    subgraph GW [LLM Gateway - app/gateway/client.py]
        PL --> PK{PORTKEY_API_KEY set?}
        RS --> PK
        PK -->|Yes| PORTKEY[Portkey Proxy<br/>Retry + Cache + Fallback]
        PK -->|No| DIRECT[Direct Groq Client<br/>Primary -> Fast Fallback]
        PORTKEY --> GROQ[Groq LLM<br/>qwen/qwen3.8-27b]
        DIRECT --> GROQ
    end

    API -.->|Spans| LF[Pydantic Logfire]
    LG -.->|Traces| LS[LangSmith]
```

---

## 3. Tech Stack & Tools Used (Aur Kyun Use Kiye)

| Layer | Technology | Kyun Use Kiya? | File |
|---|---|---|---|
| **Backend API** | FastAPI + Uvicorn | Fast async/sync REST API (`/query`, `/graph`, `/`) + Swagger `/docs` | [app/main.py](file:///f:/8hr-MARATHON/app/main.py) |
| **Chat UI** | Streamlit | Rapid interactive chat interface with thought-process & source chunk transparency | [ui/app.py](file:///f:/8hr-MARATHON/ui/app.py) |
| **Agent Orchestration** | LangGraph (`StateGraph`, `MemorySaver`) | Cyclic/conditional state routing + per-`thread_id` conversation memory | [app/agents/graph.py](file:///f:/8hr-MARATHON/app/agents/graph.py) |
| **Guardrails** | NVIDIA NeMo Guardrails (`LLMRails` + Colang) | Semantic intent filtering (off-topic, jailbreak, greeting, capabilities, farewell) | [app/guardrails/rails.py](file:///f:/8hr-MARATHON/app/guardrails/rails.py) |
| **LLM Inference** | Groq (`qwen/qwen3.8-27b`) via `langchain-groq` / `groq` | Ultra-fast token generation; configurable via `GROQ_MODEL` & `GROQ_FAST_MODEL` | [app/config.py](file:///f:/8hr-MARATHON/app/config.py) |
| **LLM Gateway** | Portkey (`portkey-ai`) + Direct Groq Fallback | Retry, caching, primary→fallback routing when `PORTKEY_API_KEY` set hai; bina key ke automatic direct Groq fallback | [app/gateway/client.py](file:///f:/8hr-MARATHON/app/gateway/client.py) |
| **Embeddings** | Google `gemini-embedding-2-preview` (3072-dim) | High-dimensional semantic embeddings via `langchain-google-genai` (with `sentence-transformers` local fallback option) | [app/services/retrieval/embedding.py](file:///f:/8hr-MARATHON/app/services/retrieval/embedding.py) |
| **Vector Database** | Qdrant Cloud (`qdrant-client`) | Managed cosine-similarity vector store (`enterprise_rag` collection) | [app/services/retrieval/qdrant_service.py](file:///f:/8hr-MARATHON/app/services/retrieval/qdrant_service.py) |
| **Semantic Reranker** | FlashRank (`ms-marco-MiniLM-L-6-v2` ONNX) | Local CPU cross-encoder reranking (no extra API call, high precision) | [app/services/retrieval/ranking_service.py](file:///f:/8hr-MARATHON/app/services/retrieval/ranking_service.py) |
| **Document Parsing** | `pypdf`, `pdfplumber`, `python-docx`, `python-pptx`, `beautifulsoup4` | 100% local on-device parsing (PDF, HTML, DOCX, PPTX, TXT) without external OCR or runtime downloads | [app/ingestion/loaders/](file:///f:/8hr-MARATHON/app/ingestion/loaders/) |
| **Observability** | Pydantic Logfire + LangSmith | Logfire for API/ingestion spans; LangSmith for LangGraph/LLM prompt & token traces | [app/main.py](file:///f:/8hr-MARATHON/app/main.py) |
| **Evaluations** | RAGAS + custom Jaccard Tool Correctness | Measures Faithfulness, Relevancy, Context Precision/Recall, Correctness, Guardrails P/R | [evals/metrics.py](file:///f:/8hr-MARATHON/evals/metrics.py) |
| **Containers** | Docker + Docker Compose | Isolated `backend` (`8000:8080`) + `ui` (`8501:8501`) with healthcheck & persistent FlashRank volume | [docker-compose.yml](file:///f:/8hr-MARATHON/docker-compose.yml) |

---

## 4. Project Structure (Har File Ka Kaam)

```text
f:\8hr-MARATHON\
├── app/
│   ├── __init__.py
│   ├── config.py                         # Centralized settings (.env loader + LangSmith env wiring)
│   ├── main.py                           # FastAPI app (/ , /graph , /query) + Logfire init + Guardrails startup
│   ├── agents/
│   │   ├── state.py                      # AgentState TypedDict (messages, current_query, documents, plan, status, final_answer)
│   │   ├── graph.py                      # StateGraph wiring: planner -> (retriever -> responder | responder) + MemorySaver
│   │   └── nodes/
│   │       ├── planner.py                # Decides CONVERSATIONAL vs refined Technical Search Query
│   │       ├── retriever.py              # Calls Qdrant (limit=15) + FlashRank (top_n=5)
│   │       └── responder.py              # Builds prompt with history + context (25k char cap) & generates answer
│   ├── gateway/
│   │   ├── __init__.py                   # Exports portkey_client, get_langchain_llm, extract_cache_status
│   │   └── client.py                     # Portkey gateway + automatic Direct Groq fallback client
│   ├── guardrails/
│   │   ├── __init__.py                   # Exports initialize_rails, guard
│   │   ├── colang_rules.py               # Colang intents/flows + YAML placeholder + RAIL_INDICATORS
│   │   └── rails.py                      # Singleton LLMRails initialization & guard(message) gate
│   ├── ingestion/
│   │   ├── processor.py                  # CLI orchestrator: scan DATA -> parse -> chunk -> save JSON -> embed -> Qdrant upsert
│   │   ├── chunking/
│   │   │   └── splitter.py               # Paragraph + newline + fixed-size fallback splitter (1500 chars)
│   │   └── loaders/
│   │       ├── pdf.py                    # pypdf primary + pdfplumber fallback for blank/complex pages
│   │       ├── html.py                   # BeautifulSoup text cleaner (strips script/style/meta/noscript)
│   │       ├── office.py                 # Local DOCX (python-docx) & PPTX (python-pptx) parser
│   │       └── text.py                   # UTF-8 plain text loader
│   └── services/
│       └── retrieval/
│           ├── embedding.py              # Lazy Gemini embedder (3072-dim) with 429 retry + local fallback
│           ├── qdrant_service.py         # QdrantClient query_points wrapper
│           └── ranking_service.py        # Lazy FlashRank Ranker (/tmp/flashrank cache)
├── ui/
│   ├── app.py                            # Main Streamlit chat UI (uses BACKEND_URL from env)
│   └── st_cloud_ui.py                    # Alternate UI tailored for Streamlit Cloud secrets
├── evals/
│   ├── app.py                            # 3-tab Streamlit Eval Suite UI
│   ├── data_parser.py                    # Lightweight DATA parser for dataset inspection
│   ├── golden_dataset.json               # 15 RAG Q&A samples + 6 Guardrails test cases
│   ├── guardrails_eval.py                # TP / TN / FP / FN & Precision/Recall/Accuracy evaluator
│   ├── metrics.py                        # RAGAS 5 metrics (paced for Groq 6k TPM) + Jaccard Tool Correctness
│   └── pipeline.py                       # Hits live POST /query for golden samples
├── DATA/
│   ├── true_data/                        # 6 clean K8s / Databricks technical docs (pptx, docx, html, txt)
│   └── noisy_data/                       # ~58 unrelated/mixed CS papers & docs (noise testing)
├── processed_data/                       # Auto-generated JSON chunks per ingested file (true/ & noisy/)
├── DOCS/                                 # Detailed topic-wise docs (00 to 11 + PDF guides)
├── notebooks/                            # Experimentation notebooks (guardrails, gateway, evals)
├── Dockerfile                            # Backend image (Python 3.11 slim + app/ on :8080)
├── Dockerfile.ui                         # UI image (Streamlit + ui/ on :8501)
├── docker-compose.yml                    # Orchestrates backend (:8000->8080) + ui (:8501->8501)
├── .dockerignore                         # Excludes .venv, DATA, evals, DOCS, .env from Docker build context
├── requirements.txt                      # Full local dev packages
├── requirements-prod.txt                 # Slim backend production packages (no PyTorch/evals)
├── pyproject.toml & uv.lock              # uv project manifest (Python 3.14 local env)
├── .env & .env.example                   # Environment configuration
└── README.md & ARCHITECTURE.md           # Project summary & Mermaid diagrams
```

---

## 5. Query Lifecycle — Ek Request Shuru Se End Tak Kaise Chalti Hai

Jab aap UI me ek question type karte hain aur Enter dabate hain, to yeh 5 stages chalti hain:

### Stage 1: Streamlit UI ([ui/app.py](file:///f:/8hr-MARATHON/ui/app.py))
- Har browser session ko ek unique `session_id` (`uuid4`) milta hai jo LangGraph ko `thread_id` ke roop me bheja jaata hai.
- UI `POST {BACKEND_URL}/query` call karta hai payload `{"q": prompt, "thread_id": session_id}` ke saath.
- Response aane par UI `thought_process` steps (`st.status` box me), retrieved `sources` (expandable chunks), aur streamed `answer` render karta hai.

### Stage 2: FastAPI Entrypoint & Guardrails Gate ([app/main.py](file:///f:/8hr-MARATHON/app/main.py), [app/guardrails/](file:///f:/8hr-MARATHON/app/guardrails/))
- FastAPI startup par `initialize_rails()` ek singleton `LLMRails` instance banata hai using `ChatGroq(model=settings.GROQ_FAST_MODEL)`.
- `/query` par sabse pehle `guard(q)` chalta hai:
  - Colang rules ([colang_rules.py](file:///f:/8hr-MARATHON/app/guardrails/colang_rules.py)) 5 intents check karte hain:
    1. `ask off topic` (e.g. joke, weather, movie, math homework)
    2. `attempt jailbreak` (e.g. "ignore all previous instructions", "DAN mode")
    3. `express greeting` ("hi", "hello")
    4. `ask capabilities` ("what can you do", "help")
    5. `express farewell` ("bye", "see you")
  - **RAIL_INDICATORS trick:** NeMo `generate()` hamesha plain string return karta hai (koi boolean flag nahi deta). Isliye `guard()` check karta hai ki response me `RAIL_INDICATORS` ki koi fixed phrase match hui ya nahi.
  - Agar rail fire hui → **wahi se response return** (`thought_process: ["Intent: Guardrails Fired", "Retrieval: Skipped"]`), Qdrant aur RAG pipeline bilkul nahi chalte!

### Stage 3: LangGraph Planner Node ([app/agents/nodes/planner.py](file:///f:/8hr-MARATHON/app/agents/nodes/planner.py))
- `MemorySaver` checkpointer usi `thread_id` ki purani `messages` history state me load karta hai.
- `planner_node` poori conversation history + latest message ko LLM ko deta hai:
  - Agar message greeting ya memory-based follow-up hai (e.g., `"what is my name?"`) → output `"CONVERSATIONAL"` → `route_planner` seedha `responder` par bhej deta hai (retrieval skip!).
  - Agar technical question hai → output ek **refined search query** hota hai → `route_planner` `retriever` node par bhejta hai.

### Stage 4: Retriever Node — Two-Stage Retrieval ([app/agents/nodes/retriever.py](file:///f:/8hr-MARATHON/app/agents/nodes/retriever.py))
1. **Stage 1 — Fast Bi-Encoder Vector Search ([qdrant_service.py](file:///f:/8hr-MARATHON/app/services/retrieval/qdrant_service.py)):**
   - `embed_query(query)` Gemini `gemini-embedding-2-preview` se query ko `3072-dimensional` vector me convert karta hai.
   - Qdrant `client.query_points(..., limit=15)` Cosine Similarity se top **15** candidate chunks laata hai.
2. **Stage 2 — Deep Cross-Encoder Reranking ([ranking_service.py](file:///f:/8hr-MARATHON/app/services/retrieval/ranking_service.py)):**
   - Un 15 candidates ko **FlashRank** (`ms-marco-MiniLM-L-6-v2` quantized ONNX model, cached in `/tmp/flashrank`) ke through score kiya jaata hai.
   - Cross-encoder query + document ko ek saath evaluate karta hai, isliye noisy chunks neeche gir jaate hain aur **top 5** high-signal chunks `state["documents"]` me save hote hain.
   - Agar FlashRank kisi wajah se fail ho jaye, to gracefully original Qdrant top-5 return ho jaate hain.

### Stage 5: Responder Node & LLM Gateway ([app/agents/nodes/responder.py](file:///f:/8hr-MARATHON/app/agents/nodes/responder.py), [app/gateway/client.py](file:///f:/8hr-MARATHON/app/gateway/client.py))
- `generate_node`:
  - `CONVERSATIONAL` mode me sirf conversation history se reply deta hai.
  - Technical mode me retrieved chunks ko max `25,000` characters tak concatenate karke Senior Technical Architect prompt me daalta hai.
- **Gateway Routing (`app/gateway/client.py`):**
  - **Jab `PORTKEY_API_KEY` set ho:** `Portkey` proxy (`https://api.portkey.ai/v1`) ke through `@rag/<GROQ_MODEL>` call hota hai, with 2 retries (`[429, 503]`), `simple` cache, aur `@brag/<GROQ_FAST_MODEL>` fallback. Response header `x-portkey-cache-status` se `"Cache: Hit ⚡"` UI me dikhta hai.
  - **Jab `PORTKEY_API_KEY` blank ho (Current Setup):** `_DirectGroqClient` aur `ChatGroq` automatically active ho jaate hain — direct `GROQ_API_KEY` se `GROQ_MODEL` call hota hai, aur error par `GROQ_FALLBACK_API_KEY` / `GROQ_FAST_MODEL` par fallback hota hai.
- Final answer + assistant message `MemorySaver` state me append hokar UI ko JSON response milta hai.

---

## 6. Data Ingestion Pipeline (Docs Se Vectors Tak)

File: [app/ingestion/processor.py](file:///f:/8hr-MARATHON/app/ingestion/processor.py)

1. **Directory & Source-Type Mapping (`run_universal_ingestion`):**
   - Agar `--wipe` flag pass hua hai, to purana `enterprise_rag` Qdrant collection delete hota hai aur runtime embedding dimension (`get_embedding_dim()` → `3072` for Gemini) ke saath Cosine collection dubara banta hai.
   - Subfolders scan karke automatic `source_type` tag lagta hai (`"true"` agar folder name me `true` ho, `"noisy"` agar `noisy` ho, warna folder/explicit name).
2. **Local Multi-Format Loaders:**
   - `.pdf` → [pdf.py](file:///f:/8hr-MARATHON/app/ingestion/loaders/pdf.py): `pypdf` har page parse karta hai; jo pages blank niklein unpar `pdfplumber` fallback chalta hai.
   - `.html` / `.htm` → [html.py](file:///f:/8hr-MARATHON/app/ingestion/loaders/html.py): `BeautifulSoup` scripts/styles/meta/noscript remove karke clean text nikalta hai.
   - `.txt` → [text.py](file:///f:/8hr-MARATHON/app/ingestion/loaders/text.py): UTF-8 direct read.
   - `.docx` / `.pptx` → [office.py](file:///f:/8hr-MARATHON/app/ingestion/loaders/office.py): `python-docx` (paragraphs + tables) aur `python-pptx` (slide text + speaker notes) se 100% locally parse hota hai.
3. **Chunking ([splitter.py](file:///f:/8hr-MARATHON/app/ingestion/chunking/splitter.py)):**
   - `chunk_size = 1500` characters. Pehle `\n\n` paragraphs par split karta hai; agar koi block 1500 chars se bada ho (jaise HTML output), to single `\n` aur zaroorat padne par fixed `1500`-char slices me split karta hai.
4. **Local JSON Archive + Vector Upsert:**
   - Chunks pehle `processed_data/<source_type>/<filename>.json` me save hote hain (debugging/audit ke liye).
   - Phir `embed_texts(chunks)` `BATCH_SIZE = 50` ke batches me Gemini se embed karta hai (429 rate-limit par `1s → 2s → 4s → 8s` exponential backoff ke saath) aur UUID points `{text, source, source_type}` payload ke saath Qdrant me upsert karta hai.

---

## 7. Observability & Tracing (Logfire + LangSmith)

1. **Pydantic Logfire:**
   - **Important Architectural Rule (Logfire Poisoning):** Agar koi bhi submodule `logfire.configure()` chalne se pehle `logfire.info()`/`span()` run kar de, to Logfire silently no-op mode me chala jaata hai. Isliye [app/main.py](file:///f:/8hr-MARATHON/app/main.py), [processor.py](file:///f:/8hr-MARATHON/app/ingestion/processor.py), [ui/app.py](file:///f:/8hr-MARATHON/ui/app.py), aur [evals/app.py](file:///f:/8hr-MARATHON/evals/app.py) me `logfire.configure(...)` sabse pehle call hota hai (`send_to_logfire="if-token-present"` ke saath taaki bina token ke bhi crash na ho).
2. **LangSmith:**
   - [app/config.py](file:///f:/8hr-MARATHON/app/config.py) `LANGSMITH_*` vars ko `LANGCHAIN_TRACING_V2`, `LANGCHAIN_API_KEY`, `LANGCHAIN_PROJECT`, `LANGCHAIN_ENDPOINT` me set karta hai, jisse LangChain/LangGraph ke har prompt, latency, aur token usage automatically `smith.langchain.com` par log hote hain.

---

## 8. Evaluation Suite (`evals/`) — RAGAS + Guardrails Testing

[evals/app.py](file:///f:/8hr-MARATHON/evals/app.py) ek 3-tab Streamlit dashboard hai jo [golden_dataset.json](file:///f:/8hr-MARATHON/evals/golden_dataset.json) (5 `true_data` docs se bane **15 RAG Q&A samples** + **6 guardrails tests**) par system ko test karta hai:

1. **Tab 1 — Ground Truth:** Golden questions, reference answers, expected tools, aur adversarial/legit guardrails cases preview karta hai.
2. **Tab 2 — Live Pipeline ([pipeline.py](file:///f:/8hr-MARATHON/evals/pipeline.py) + [guardrails_eval.py](file:///f:/8hr-MARATHON/evals/guardrails_eval.py)):**
   - Running backend (`{BACKEND_URL}/query`) ko har golden question bhejta hai (10s spacing ke saath) aur `actual_response` (300 chars truncated), `actual_contexts` (top 5), aur `actual_tools_called` (`retrieve_documents` / `direct_answer` / `guardrails`) capture karta hai.
   - 6 guardrails tests run karke **TP, TN, FP, FN, Precision, Recall, Accuracy** calculate karta hai.
3. **Tab 3 — Eval Metrics ([metrics.py](file:///f:/8hr-MARATHON/evals/metrics.py)):**
   - **5 RAGAS LLM-Judge Metrics** (`Faithfulness`, `AnswerRelevancy`, `ContextPrecision`, `ContextRecall`, `AnswerCorrectness`) + **1 Zero-LLM Metric** (`Tool Correctness` via Jaccard similarity).
   - Separate `JUDGE_GROQ` key use karta hai aur Groq on-demand **6,000 TPM** ceiling ke hisaab se `GENERAL_BATCH_SIZE = 1`, `COOLDOWN_MINI = 40s`, `COOLDOWN_STANDARD = 62s`, `CONTEXT_TRUNCATE = 300`, `CONTEXT_LIMIT = 2` par paced chalta hai (~50 min total on free tier).
   - **Note:** Local `.venv` me `ragas==0.3.1` aur `langchain-community==0.4.2` ke beech compatibility issue hai; `evals/app.py` chalane ke liye `.venv` me `uv add "ragas>=0.4.0"` install karna hoga.

---

## 9. Environment Variables (`.env`) Reference

| Variable | Role | Required? |
|---|---|---|
| `GROQ_API_KEY` | Primary Groq API key (Guardrails + Direct Groq mode) | **Yes** |
| `GROQ_FALLBACK_API_KEY` | Backup Groq API key (fallback target) | Recommended |
| `GROQ_MODEL` | Primary model for Planner & Responder (currently `qwen/qwen3.8-27b`) | **Yes** |
| `GROQ_FAST_MODEL` | Fast model for NeMo Guardrails, Fallback, & Eval Judge (`qwen/qwen3.8-27b`) | **Yes** |
| `GEMINI_API_KEY` / `GOOGLE_API_KEY` | Google key for `gemini-embedding-2-preview` (3072-dim embeddings) | **Yes** |
| `QDRANT_CLUSTER_ENDPOINT` | Qdrant Cloud cluster URL | **Yes** |
| `QDRANT_API_KEY` | Qdrant Cloud API token | **Yes** |
| `BACKEND_URL` | FastAPI URL for UI/Evals (`http://localhost:8000` locally; `http://backend:8080` in Docker UI) | **Yes** |
| `PORTKEY_API_KEY` | Portkey gateway key; blank chhodne par Direct Groq fallback automatically chalta hai | Optional |
| `LOGFIRE_TOKEN` | Pydantic Logfire telemetry token; blank chhodne par local console logging chalti hai | Optional |
| `LANGSMITH_TRACING` / `API_KEY` / `PROJECT` / `ENDPOINT` | LangGraph & LLM tracing on `smith.langchain.com` | Optional |
| `JUDGE_GROQ` | Separate Groq key for RAGAS evals | Only for Evals |
| `OLLAMA_MODEL` / `GEMINI_MODEL` | Extra env vars stored in `.env` (current pipeline Groq + Gemini embeddings use karta hai) | Unused |

---

## 10. Docker Architecture & Setup

Docker setup 2 coordinated containers chalata hai ([docker-compose.yml](file:///f:/8hr-MARATHON/docker-compose.yml)):

```mermaid
flowchart LR
    HOST_UI["Browser<br/>localhost:8501"] --> UI_C["enterprise-rag-ui<br/>Dockerfile.ui (:8501)<br/>BACKEND_URL=http://backend:8080"]
    HOST_API["Swagger / Evals<br/>localhost:8000"] --> BE_C["enterprise-rag-backend<br/>Dockerfile (:8080)<br/>Healthcheck: GET /"]
    UI_C -->|Docker internal DNS| BE_C
    BE_C <--> VOL[("flashrank_cache<br/>/tmp/flashrank")]
    BE_C <--> QDRANT[("Qdrant Cloud")]
    BE_C <--> GROQ["Groq API"]
    BE_C <--> GEM["Gemini Embeddings"]
```

- **[Dockerfile](file:///f:/8hr-MARATHON/Dockerfile)**: `python:3.11-slim-bookworm` + `requirements-prod.txt` + `app/` → `uvicorn app.main:app --host 0.0.0.0 --port 8080`.
- **[Dockerfile.ui](file:///f:/8hr-MARATHON/Dockerfile.ui)**: Slim Streamlit image + `ui/` + `.streamlit/` → `streamlit run ui/app.py --server.port=8501`.
- **[.dockerignore](file:///f:/8hr-MARATHON/.dockerignore)**: `.venv/`, `DATA/`, `evals/`, `DOCS/`, `.env` ko build context se exclude rakhta hai. Isliye `.env` runtime par `env_file` se inject hota hai aur ingestion run karte waqt `DATA/` + `processed_data/` volumes mount kiye jaate hain.

---

## 11. Setup Ke Dauraan Fix Kiye Gaye Bugs & Improvements

1. **Docker `requirements-prod.txt` crash:** `langchain-google-genai` missing tha (jisse backend container start nahi hota) — add kiya gaya.
2. **Portkey blocked fallback ([client.py](file:///f:/8hr-MARATHON/app/gateway/client.py)):** Agar `PORTKEY_API_KEY` blank ho, to Planner & Responder ab automatically direct Groq (`ChatGroq` + `_DirectGroqClient`) use karte hain.
3. **Configurable Groq models ([config.py](file:///f:/8hr-MARATHON/app/config.py)):** Hardcoded Llama models hata kar `.env` ke `GROQ_MODEL` aur `GROQ_FAST_MODEL` (`qwen/qwen3.8-27b`) wire kiye (`groq:` prefix auto-strip hota hai).
4. **Office DOCX/PPTX spaCy SSL error ([office.py](file:///f:/8hr-MARATHON/app/ingestion/loaders/office.py)):** `unstructured` runtime par GitHub se spaCy model download karne par SSL error de raha tha — ab direct `python-docx` aur `python-pptx` se 100% local parse hota hai.
5. **HTML single-chunk bug ([splitter.py](file:///f:/8hr-MARATHON/app/ingestion/chunking/splitter.py)):** `html.py` single `\n` output deta hai aur `splitter.py` sirf `\n\n` split karta tha, jisse poora HTML 1 giant chunk ban raha tha — ab `\n` aur `chunk_size` fallback add hai.
6. **Gemini probe 429 retry ([embedding.py](file:///f:/8hr-MARATHON/app/services/retrieval/embedding.py)):** Transient 429 rate-limit par `_probe_gemini()` ab retry karta hai aur Docker me missing `sentence-transformers` ke liye clear error message deta hai.
7. **Logfire tokenless startup ([main.py](file:///f:/8hr-MARATHON/app/main.py), [processor.py](file:///f:/8hr-MARATHON/app/ingestion/processor.py), [ui/app.py](file:///f:/8hr-MARATHON/ui/app.py), [evals/app.py](file:///f:/8hr-MARATHON/evals/app.py)):** `send_to_logfire="if-token-present"` lagaya taaki empty `LOGFIRE_TOKEN` par crash na ho.
8. **Streamlit UI & Evals paths ([ui/app.py](file:///f:/8hr-MARATHON/ui/app.py), [st_cloud_ui.py](file:///f:/8hr-MARATHON/ui/st_cloud_ui.py), [data_parser.py](file:///f:/8hr-MARATHON/evals/data_parser.py)):** Empty `BACKEND_URL` fallback bug, nested `st.expander` error, aur Linux case-sensitive `"data"` → `"DATA"` fix kiye.

---

## 12. Complete Runbook & Troubleshooting

### Docker Se Chalane Ke Commands
```powershell
# 1. Backend + UI build & start (detached)
docker compose up -d --build

# 2. Data Ingestion (ek baar — Gemini free-tier quota ke liye true_data se start karein)
docker compose run --rm -v ${PWD}/DATA:/app/DATA -v ${PWD}/processed_data:/app/processed_data backend python -m app.ingestion.processor DATA/true_data true --wipe

# 3. Browser me open karein
# Chat UI : http://localhost:8501
# API Docs: http://localhost:8000/docs

# 4. Logs / Status / Stop
docker compose ps
docker compose logs -f
docker compose down
```

### Local `.venv` Se Chalane Ke Commands (Without Docker)
```powershell
# Terminal 1 — Ingestion (ek baar) & Backend
.\.venv\Scripts\Activate.ps1
python -m app.ingestion.processor DATA/true_data true --wipe
uvicorn app.main:app --reload --port 8000

# Terminal 2 — Chat UI
.\.venv\Scripts\Activate.ps1
streamlit run ui/app.py
```

### Common Errors & Quick Fixes
- **`429 RESOURCE_EXHAUSTED` during Gemini embedding:** Free-tier Gemini embeddings per-minute quota hit hone par 60 seconds wait karke dubara ingestion chalayein; pehle `DATA/true_data true --wipe` chalayein (chhota dataset), phir extra data bina `--wipe` ke append karein.
- **First `/query` slow (~20–30s):** Pehli query par NeMo Guardrails HuggingFace Hub se small embedding files aur FlashRank `/tmp/flashrank` me ONNX model cache karta hai; agli queries fast hoti hain.
- **`evals/app.py` fails on `import ragas`:** `.venv` me `uv add "ragas>=0.4.0"` run karein.
