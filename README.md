# ResearchLens

A **multi-paper scientific RAG, evidence-traceable extraction, cross-paper comparison, and research-gap analysis platform** with a handcrafted HTML/CSS/JS **Research Notebook** interface (plus a Streamlit fallback and CLI).

Upload multiple PDF research papers into a single unified corpus while preserving strict source tracking (`Paper 1`, `Paper 2`, …), exact page numbers, structured table rows, and verbatim quote verification.

---

## Key Capabilities

- **Multi-Paper PDF & Table Ingestion** — Normalizes PDF extraction artifacts (ligatures, math symbols, hyphenation, terminology), auto-extracts quantitative data tables via PyMuPDF (`find_tables()`), filters layout/author noise, and excludes accepted table bounding boxes from prose extraction to prevent duplicate chunks.
- **Comparison-Aware Hybrid Retrieval** — Combines dense **FAISS** vector search (`all-MiniLM-L6-v2`, 384-dim) with **BM25** lexical search via **Reciprocal Rank Fusion (RRF)**, exact dataset-row lookup, and per-paper round-robin balancing so comparative queries never drop one of the compared papers.
- **Metric-Specific Reranking & Completeness Fallback** — Cross-Encoder reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`) with bounded metric-specific numerical bonuses (separating count/distribution table queries from decimal AUC/CI queries), bare figure-caption penalties, and targeted fallback retrieval when headline results, confidence intervals, or differences are missing.
- **Streaming Grounded Answers** — Live Server-Sent Events (SSE) streaming from **Gemini** (`google-genai`), normalized answer caching, strict filename/page citations, and per-stage latency tracking (`retrieval`, `rerank`, `TTFT`, `total`).
- **Evidence-Traceable Paper Profiles (`v1.2-lean`)** — Extracts typed Pydantic profiles with `Decimal` quote-level numeric verification, counted-entity/unit checking (`patients` vs. `examinations` vs. `mammograms`), separate quality metrics (`field_coverage`, `evidence_coverage`, `extraction_accuracy`), and independent evidence strength labels (`strong`, `moderate`, `interpretive`, `unverified`).
- **Formal Cross-Paper Comparison Engine** — Rule-based comparability checks (`directly_comparable`, `partially_comparable`, `not_directly_comparable`, `insufficient_evidence`), CI-overlap caveats, screening vs. diagnostic checks, operating-point checks, and within-paper distinction detection (`distinct_roles`, `distinct_cohorts`, `potential_conflict`).
- **Research Gap Analysis** — Separates scientific findings (`observed_gap`, `potential_gap`, `research_hypothesis`) from **input data-quality issues**, applies overclaim detection, and attaches explicit corpus-scope disclaimers.
- **4-Dimension Evaluation Framework** — Offline benchmark suite scoring Retrieval, Extraction, Comparison, and Research Gap quality against a manually verified gold dataset (`data/eval/gold_standard.json`).
- **Custom Research Notebook Web App** — Zero-new-dependency **Starlette + Uvicorn** backend serving a calm, bright-ivory & fountain-ink HTML/CSS/JS frontend with 5 views (`Notebook`, `Comparison`, `Gaps`, `Evaluation`, `Corpus`), custom SVG head-to-head dumbbell chart, `0 → 1` bar charts, drag-and-drop PDF upload, and CSV/Markdown/JSON exports.

---

## Architecture

```mermaid
flowchart LR
    PDF["PDF Manuscripts\n(data/raw/)"] --> Norm["Text Normalizer\n+ Table Extraction\n(bbox dedup)"]
    Norm --> Corpus["Unified Corpus\n(unified_chunks.json)"]
    Corpus --> FAISS["FAISS Index\n(all-MiniLM-L6-v2)"]
    Corpus --> BM25["BM25 Index"]

    Q["User Query"] --> Resolve["Target Paper Resolver\n(Paper 1..N Registry)"]
    Resolve --> Hybrid["Per-Paper Hybrid Search\n(FAISS + BM25 → RRF)"]
    FAISS --> Hybrid
    BM25 --> Hybrid
    Hybrid --> Rerank["Cross-Encoder Reranker\n+ Metric Bonus"]
    Rerank --> Validate["Evidence Completeness\n& Round-Robin Balance"]
    Validate --> Gemini["Gemini Streaming\n(SSE + Cache)"]

    Corpus --> Extract["Structured Profile\nExtraction (v1.2-lean)"]
    Extract --> Compare["Formal Comparison\nEngine"]
    Compare --> Gaps["Research Gap\nDetector & Validator"]
    Compare --> UI["Research Notebook UI\n(server.py + web/)"]
    Gaps --> UI
    Gemini --> UI
```

---

## Benchmark Scorecard

Latest verified offline run across **5 papers** (**820 indexed vectors**: 650 prose chunks + 170 table rows) using gold dataset **`v1.1`** ([`data/eval/latest_eval_report.json`](data/eval/latest_eval_report.json)):

| Dimension | Metric | Score |
| --- | --- | :---: |
| **A. Retrieval Quality** *(11 cases)* | `Recall@5` / `Recall@10` | `0.864` / `0.947` |
| | `Hit@5` | **`1.000`** *(11/11)* |
| | `Normalized Precision@5` / Raw `P@5` | `0.864` / `0.382` |
| | `MRR` | **`0.894`** |
| | `Source Isolation Accuracy` | **`1.000`** |
| **B. Extraction Quality** | `Field Precision` / `Field Recall` | `1.000` / `1.000` |
| | `Numeric Accuracy` | `1.000` |
| | `Evidence Attribution Accuracy` | `1.000` |
| | `Unit / Entity Accuracy` | `1.000` |
| **C. Comparison Quality** | `Comparability Classification Acc` | `1.000` |
| | `Metric-Role Classification Acc` | `1.000` |
| | `False Comparability Rate` | `0.000` |
| | `Conflict Detection Accuracy` | `1.000` |
| **D. Research Gap Quality** | `Unsupported Gap Rate` | `0.000` |
| | `Overclaim Detection Accuracy` | `1.000` |
| | `Evidence Traceability` | `1.000` |
| | `Observation vs. Hypothesis Acc` | `1.000` |

> **Note on raw `Precision@5`:** With 1–2 gold chunks per question on most cases, the mathematical oracle ceiling of `hits/5` is far below `1.000`. `Normalized P@5` (`hits / min(5, #gold)`) adjusts for that denominator cap.

---

## Quick Start (Windows PowerShell)

### 1. Environment & Dependencies

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

*(If PowerShell allows script execution, you can activate with `.venv\Scripts\Activate.ps1`; otherwise invoke `.venv\Scripts\python.exe` directly.)*

> The custom web UI (`server.py`) uses `starlette`, `uvicorn`, and `python-multipart`, which are installed alongside `streamlit` in `requirements.txt`.

### 2. Configure `.env`

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key_here
# Optional overrides (defaults shown):
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_TIMEOUT=30
GEMINI_THINKING_LEVEL=low
GEMINI_MAX_OUTPUT_TOKENS=768
GEMINI_MAX_CONTEXT_CHARS=5200
```

### 3. Launch the Research Notebook Web App (Recommended)

```powershell
.venv\Scripts\python.exe server.py
```

Open **http://127.0.0.1:8000** in your browser. Models lazy-load in the background while the UI renders immediately.

### Alternative Interfaces

- **Streamlit UI (fallback):**
  ```powershell
  .venv\Scripts\streamlit.exe run app.py
  ```
- **Interactive CLI:**
  ```powershell
  .venv\Scripts\python.exe src\search.py
  ```

---

## CLI Pipeline Commands

Run these from the project root to rebuild data artifacts or re-run evaluations offline/online:

```powershell
# 1. Build unified multi-paper corpus (text + auto/curated tables with bbox dedup)
.venv\Scripts\python.exe src\build_unified_corpus.py

# 2. Generate embeddings and build FAISS index + metadata
.venv\Scripts\python.exe src\build_vector_index.py

# 3. Extract structured PaperProfiles via Gemini
.venv\Scripts\python.exe src\extract_profile.py                       # missing only
.venv\Scripts\python.exe src\extract_profile.py --only "mammography"  # matching paper(s)
.venv\Scripts\python.exe src\extract_profile.py --force               # re-extract all
.venv\Scripts\python.exe src\extract_profile.py --revalidate          # offline QA check

# 4. Generate cross-paper comparison & research gap reports
.venv\Scripts\python.exe src\comparison_engine.py
.venv\Scripts\python.exe src\gap_reporter.py

# 5. Run the 4-dimension evaluation suite (saves data/eval/latest_eval_report.json)
.venv\Scripts\python.exe src\eval_framework.py
```

---

## Web API Reference (`server.py`)

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/` | Serves the Research Notebook SPA (`web/index.html`) |
| `GET` | `/api/status` | Model readiness, indexed papers, vector count, MRR, cache stats |
| `GET` | `/api/dashboard?papers=...` | Paper cards, head-to-head pairs, cohort AUCs, sample sizes, comparison & gap reports |
| `GET` | `/api/eval` | Latest 4-dimension evaluation JSON report |
| `GET` | `/api/chunks?paper=&type=&q=&limit=` | Corpus composition, length histogram, and filtered passages |
| `POST` | `/api/chat` | SSE streaming RAG answer (`sources`, `token`, `done`, `error` events) |
| `POST` | `/api/upload` | Multipart PDF upload (`append` / `replace`), index rebuild, auto profile extraction |
| `DELETE` | `/api/papers/{source_file}` | Removes paper & profile and rebuilds vector index |
| `POST` | `/api/profiles/extract` | Extracts missing, single, or all (`"__all__"`) paper profiles |
| `POST` | `/api/cache/clear` | Clears in-memory normalized answer cache |
| `GET` | `/api/export/{comparison\|gaps}.{csv\|md\|json}` | Downloads structured comparison or gap reports |

---

## Project Structure

```text
research_assistant/
├── server.py                  # Starlette + Uvicorn API & SSE streaming server
├── web/
│   ├── index.html             # Research Notebook SPA shell (5 views)
│   ├── styles.css             # Sunlit ivory, butter-rail & fountain-ink stylesheet
│   └── app.js                 # Zero-dependency frontend, SSE client & SVG charts
├── app.py                     # Alternative Streamlit UI (with Altair charts)
├── main.py                    # Early single-PDF inspection entry script
├── requirements.txt
├── .streamlit/config.toml
├── data/
│   ├── raw/                   # Source PDF research papers
│   ├── paper_registry.json    # Persistent Paper 1..N alias registry
│   ├── processed/             # unified_chunks.json & optional curated table_chunks.json
│   ├── index/                 # research.faiss & research_metadata.json
│   ├── profiles/              # Cached structured PaperProfile JSON files
│   ├── comparisons/           # latest_comparison.json & latest_gap_report.json
│   └── eval/                  # gold_standard.json & latest_eval_report.json
└── src/
    ├── paper_registry.py      # Permanent Paper N alias mapping
    ├── text_normalizer.py     # Ligature, symbol, hyphenation & term normalization
    ├── build_unified_corpus.py# Multi-paper text + table extraction (bbox dedup)
    ├── build_vector_index.py  # SentenceTransformer embedding + FAISS builder
    ├── ingest.py              # Reusable UI ingestion (append / replace / remove)
    ├── bm25_search.py         # BM25 lexical index & search
    ├── reranker.py            # Cross-Encoder + metric-specific numerical scoring
    ├── search.py              # Hybrid search, RRF, completeness fallback & CLI
    ├── generator.py           # Lazy Gemini client, context packing & streaming
    ├── paper_schema.py        # Pydantic v2 PaperProfile schema (v1.2-lean)
    ├── extract_profile.py     # Gemini extractor + quote/unit/entity verification
    ├── comparison_schema.py   # Pydantic schema for formal comparison reports
    ├── metric_normalizer.py   # Metric name, numeric value, unit & entity normalization
    ├── comparability.py       # Rule-based comparability, CI overlap & conflict checks
    ├── comparison_engine.py   # Cross-paper comparison coordinator & markdown export
    ├── gap_schema.py          # Pydantic schema for gaps vs. data-quality issues
    ├── gap_detector.py        # Corpus-level gap & hypothesis detection
    ├── gap_validator.py       # Overclaim check, grounding & confidence capping
    ├── gap_reporter.py        # Gap report coordinator & formatting
    ├── eval_framework.py      # 4-dimension offline evaluation suite
    ├── evaluate_rag.py        # Live end-to-end retrieval & citation checks
    ├── dashboard_charts.py    # Altair chart builders for Streamlit fallback
    └── test_gemini.py         # Quick Gemini connectivity test
```

*(Other scripts in `src/` such as `inspect_*.py`, `extract_images.py`, `column_detector.py`, and `reconstruct_table.py` are standalone PDF layout/table exploration utilities.)*

---

## Indexed Reference Corpus

Permanent aliases stored in [`data/paper_registry.json`](data/paper_registry.json):

| Alias | Filename |
| --- | --- |
| **Paper 1** | `deep-learning-in-mammography-diagnostic-accuracy-of-a.pdf` |
| **Paper 2** | `standalone_ai_for_breast_cancer_detection_in_mamography.pdf` |
| **Paper 3** | `Breast_Cancer_Classification_Using_Deep_Learning_Approaches_and_Histopathology_Image_A_Comparison_Study.pdf` |
| **Paper 4** | `Impact of artificial intelligence in breast cancer screening with mammography.pdf` |
| **Paper 5** | `International evaluation of an AI system for breast cancer screening.pdf` |

Additional uploaded PDFs automatically receive `Paper 6`, `Paper 7`, and so on without renumbering existing papers.

---

## Troubleshooting & Notes

- **First-launch model loading:** If the workspace resides inside OneDrive, cold imports of PyTorch/`sentence-transformers` can take ~15–45s; subsequent starts are faster (~10s). Both embedding and Cross-Encoder loaders prefer `local_files_only=True` before falling back to Hugging Face downloads.
- **Gemini timeouts:** The default model is `gemini-3.5-flash-lite` (fast, reliable streaming). Set `GEMINI_MODEL` in `.env` if you want to try a different Gemini model.
- **Stale CSS/JS in browser:** After frontend edits, press **`Ctrl + Shift + R`** for a hard refresh.
- **Scope disclaimer:** Research gap findings reflect patterns observed *within the currently indexed papers* and should not be interpreted as exhaustive claims about the broader scientific literature.
- **Secrets:** Never commit `.env` or share `GEMINI_API_KEY`.
