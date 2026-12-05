# 🧠 NeuroRoute AI — Self-Optimizing AI Inference Architecture

NeuroRoute AI is an intelligent AI inference orchestration platform built for the **SpectoV National Hackathon**. Rather than forwarding every user prompt to a single fixed LLM, NeuroRoute analyzes query complexity, task requirements, document dependencies, and computational budgets to dynamically choose the right execution pathway, verify the result, and escalate automatically if quality checks fail.

---

## Key Features

- **Two-Tier Complexity Analyzer**: Evaluates incoming queries into `LOW`, `MEDIUM`, `HIGH`, and `CRITICAL` levels across `FACTUAL`, `MATH`, `CODE`, `DOCUMENT`, `REASONING`, and `CREATIVE` task types using fast rule-based linguistic/structural signals with an optional lightweight LLM classification fallback for ambiguous queries.
- **Dynamic Routing Engine**: Selects from 7 distinct execution routes (`lightweight`, `advanced`, `rag`, `math_tool`, `code_tool`, `multi_model`, `hybrid`) based on complexity, task type, active tools, document availability, model availability, and budget mode.
- **Configurable Multi-Provider Model Registry**: Supports Groq (`openai/gpt-oss-20b`, `openai/gpt-oss-120b`), Google Gemini (`gemini-3.5-flash-lite`), and OpenAI (`gpt-4o-mini`) via pluggable adapters without hardcoding API keys or tying routing logic to one vendor.
- **Retrieval-Augmented Generation (RAG)**: Supports PDF upload and text extraction (`PyMuPDF` with automatic pure-Python `pypdf` fallback when native DLLs are restricted), sentence-aware word chunking, local CPU embeddings (`sentence-transformers/all-MiniLM-L6-v2`), persistent vector indexing (`FAISS` on Python < 3.15 with automatic normalized NumPy cosine-similarity fallback on Python 3.15+), and source citation tracking.
- **Deterministic Computation Tools**:
  - **SymPy Calculator**: Natural-language & symbolic math extraction for arithmetic, percentages, equations, derivatives, definite/indefinite integrals, and safe AST-evaluated numerical fallback.
  - **Sandboxed Code Executor**: AST-validated Python execution in an isolated subprocess (`python -I`) with strict import whitelisting, blocked builtins/attributes, and hard timeouts.
- **Confidence & Verification Engine**: Separately tracks `model_reported_confidence`, `evidence_coverage`, `verification_score`, and `quality_assessment` (`HIGH`, `ACCEPTABLE`, `LOW`, `FAILED`, `UNVERIFIED`) across `none`, `self_check`, `cross_model`, and `tool_verify` strategies.
- **Automatic Escalation Engine**: Detects verification failures, feeds failure diagnostics back into prompts, upgrades to stronger model tiers within retry/tier/cost/time limits, and prevents infinite retry loops.
- **Budget Modes**: `Economy`, `Balanced`, and `Quality` modes directly alter model tier selection, verification strategy, RAG `top_k`, retry counts, and escalation ceilings.
- **SQLite Persistence & Full Observability**: Persists executions, per-step traces, escalation events, and benchmark runs in SQLite.
- **6-Page Streamlit Dashboard & Benchmark Suite**: Includes Dashboard, AI Playground, NetworkX + Graphviz Routing Visualizer, Model Management, Analytics (with Fixed vs Dynamic Benchmark tab), and Execution History with CSV export.

---

## System Architecture

```mermaid
flowchart TD
    A[User Input] --> B[Input Preprocessor]
    B --> C[Complexity Analyzer]
    C --> D[Budget Manager]
    D --> E[Dynamic Routing Engine]
    E -->|Optional| F[RAG Retrieval Engine]
    E -->|Optional| G[Calculator / Code Executor]
    F --> H[Primary LLM Execution]
    G --> H
    H --> I[Verification Engine]
    I -->|Pass| J[SQLite + Execution Tracer]
    I -->|Fail within Budget| K[Escalation Engine]
    K --> H
    J --> L[Final Response + Execution Trace]
```

---

## Project Folder Structure

```text
neuro_route_ai/
├── app.py
├── config.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── core/
│   ├── __init__.py
│   ├── preprocessor.py
│   ├── complexity_analyzer.py
│   ├── budget_manager.py
│   ├── routing_engine.py
│   ├── verification_engine.py
│   ├── escalation_engine.py
│   └── execution_engine.py
├── models/
│   ├── __init__.py
│   ├── base_model.py
│   ├── groq_adapter.py
│   ├── gemini_adapter.py
│   ├── openai_adapter.py
│   └── registry.py
├── tools/
│   ├── __init__.py
│   ├── calculator.py
│   └── code_executor.py
├── rag/
│   ├── __init__.py
│   ├── document_processor.py
│   ├── embeddings.py
│   ├── vector_store.py
│   └── retrieval.py
├── tracking/
│   ├── __init__.py
│   ├── tracer.py
│   ├── cost_tracker.py
│   └── db_manager.py
├── ui/
│   ├── __init__.py
│   ├── components.py
│   ├── dashboard.py
│   ├── playground.py
│   ├── routing_visualizer.py
│   ├── model_management.py
│   ├── analytics_page.py
│   └── execution_history.py
├── benchmark/
│   ├── __init__.py
│   ├── test_dataset.json
│   ├── fixed_pipeline.py
│   ├── runner.py
│   └── evaluator.py
└── tests/
    ├── __init__.py
    ├── conftest.py
    ├── test_complexity.py
    ├── test_routing.py
    ├── test_tools.py
    ├── test_rag.py
    ├── test_verification.py
    ├── test_escalation.py
    ├── test_budget.py
    ├── test_models.py
    ├── test_tracking.py
    ├── test_execution.py
    └── test_benchmark.py
```

---

## Installation

### Prerequisites

- Python 3.10 or higher (tested on Windows 11 with Python 3.15.2)
- 8 GB RAM recommended (embedding model `all-MiniLM-L6-v2` uses ~80 MB on disk)

### Install Dependencies

```bash
cd neuro_route_ai
python -m pip install -r requirements.txt
```

> **Note on Python 3.15:** `faiss-cpu` currently only publishes wheels for Python `<3.15`. On Python 3.15+, `requirements.txt` automatically skips `faiss-cpu`, and `rag/vector_store.py` uses a normalized NumPy inner-product vector store with identical cosine-similarity search and disk persistence (`vectors.npz` + `metadata.json`).

---

## Environment Setup & API Key Configuration

1. Copy `.env.example` to `.env`:

```bash
copy .env.example .env
```

2. Add at least one (ideally two or more for cross-model verification) API key in `.env`:

- `GROQ_API_KEY`: Get a free key at [console.groq.com](https://console.groq.com) (powers `openai/gpt-oss-20b` lightweight tier and `openai/gpt-oss-120b` verification tier).
- `GEMINI_API_KEY`: Get a free key at [aistudio.google.com](https://aistudio.google.com) (powers `gemini-3.5-flash-lite` advanced tier).
- `OPENAI_API_KEY` *(optional)*: Add an OpenAI key from [platform.openai.com](https://platform.openai.com) if using `openai-gpt4o-mini`.

### Environment Variables Reference

| Variable | Default | Description |
|---|---|---|
| `GROQ_API_KEY` | `""` | Groq API key |
| `GEMINI_API_KEY` | `""` | Google Gemini API key |
| `OPENAI_API_KEY` | `""` | Optional OpenAI API key |
| `DEFAULT_BUDGET_MODE` | `balanced` | `economy`, `balanced`, or `quality` |
| `MAX_RETRIES` | `3` | Maximum retry cap |
| `MAX_ESCALATION_TIERS` | `2` | Maximum escalation tier jumps |
| `QUERY_TIMEOUT_SECONDS` | `60` | Per-API-call timeout in seconds |
| `MAX_COST_PER_QUERY_USD` | `0.05` | Cost cap per query |
| `LIGHTWEIGHT_MODEL` | `openai/gpt-oss-20b` | Groq lightweight model ID |
| `ADVANCED_MODEL` | `gemini-3.5-flash-lite` | Gemini advanced model ID |
| `VERIFICATION_MODEL` | `openai/gpt-oss-120b` | Verification model ID |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence Transformers model |
| `CHUNK_SIZE` | `512` | RAG chunk size in words |
| `CHUNK_OVERLAP` | `50` | RAG overlap in words |

Never place real API keys into source files or commit `.env`.

---

## Running the Application

```bash
cd neuro_route_ai
python -m streamlit run app.py
```

Open the local URL displayed in the terminal (default `http://localhost:8501`).

---

## Running Tests

Run the automated test suite with `pytest`:

```bash
cd neuro_route_ai
python -m pytest tests -v
```

The test suite covers complexity classification, dynamic routing, budget mode enforcement, SymPy calculator and sandboxed code execution, RAG PDF ingestion/retrieval/failures, verification separation, escalation limits and loop prevention, SQLite persistence, model adapter missing-key/error handling, end-to-end execution, and the benchmark pipeline.

---

## Running Benchmarks (Fixed vs. Dynamic Routing)

The benchmark suite compares a static `FixedPipeline` (every query sent to one model without tools, routing, or verification) against NeuroRoute's dynamic `ExecutionEngine` across a 50-query categorized dataset (`benchmark/test_dataset.json`):

1. Configure your live API keys in `.env`.
2. Launch the app (`python -m streamlit run app.py`).
3. Navigate to **Analytics → Benchmark (Fixed vs Dynamic)**.
4. Choose the baseline model, select a query range (e.g. `0` to `50`), set the API rate-limit delay (e.g. `1.0s`–`2.0s` for free tiers), and click **Run Live Benchmark**.

Results are computed from actual execution data, persisted in SQLite (`benchmark_runs`), and visualized with comparison tables and Plotly charts.

### Benchmark Methodology & Limitations

- **No Fabricated Numbers**: Costs are clearly labeled as `free_tier` (\$0.00 for free Groq/Gemini tiers) or `estimated` (calculated from token counts and configured per-1K-token rates).
- **Routing Overhead Trade-off**: Simple queries may exhibit slightly higher wall-clock latency under NeuroRoute when verification or multi-step tracing runs compared to a bare single-model call.
- **Verification Signals**: LLM-based verification scores reflect model-assessed consistency, not ground-truth factual certainty; deterministic ground-truth checking applies specifically to `tool_verify` (math and sandboxed code execution).
- **Document Queries**: Benchmark queries IDs `43`–`46` test document retrieval and require PDF documents to be uploaded first for full RAG context grounding.

---

## Live Demo Scenarios

1. **Simple Query (`Economy` Mode)**: Ask `"What is 5 + 5?"` or `"What is the capital of France?"` → routes via `lightweight` / `math_tool` with minimal overhead.
2. **Document RAG Query**: Upload a PDF in the Playground sidebar and ask `"Summarize the key points from the uploaded document."` → activates `rag` route, retrieves top-K chunks, and displays source citations (document name, page, relevance score).
3. **Complex Reasoning (`Balanced` / `Quality` Mode)**: Ask `"Compare the pros and cons of renewable energy versus fossil fuels."` → classifies as `HIGH`, selects `advanced` / `multi_model` route with `cross_model` verification.
4. **Verification Failure & Escalation**: Trigger a calculation mismatch or raise the **Verification Threshold** slider in Playground → verification catches the failure, records the reason, escalates to a stronger tier with failure feedback, and displays the full escalation DAG in **Routing Visualizer**.
5. **Budget Mode Comparison**: Run `"Explain the trade-offs between microservices and monolithic architectures."` under `Economy`, `Balanced`, and `Quality` modes to observe distinct model tiers, verification strategies, and escalation ceilings.

---

## Known Limitations

- Streamlit executes user interactions single-threadedly; production multi-tenant deployment would separate `core/` behind an async FastAPI queue.
- Scanned image-only PDFs without embedded text require OCR and are rejected cleanly with a descriptive error rather than silently returning empty context.
- AST-based subprocess sandboxing mitigates dangerous imports/builtins for demos, though production untrusted code execution requires OS containers or microVMs.
- Live LLM features and benchmarks require valid API credentials in `.env`; without API keys, the UI, tools, RAG indexing, database, and offline unit tests still function, while live inference returns explicit configuration errors.
