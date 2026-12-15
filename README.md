# Literature Review RAG

A fast, multi-user Retrieval-Augmented Generation (RAG) web application for querying, comparing, and synthesizing academic research papers. Built with **FastAPI**, **Google Gemini**, **Neon PostgreSQL (`pgvector`)**, and **KaTeX**.

**Live App:** [https://literature-review-rag.onrender.com](https://literature-review-rag.onrender.com)

---

## Key Features

* **Isolated Multi-User Workspaces:** Each browser session automatically receives a private workspace ID (`ws_...`) backed by persistent **Neon PostgreSQL (`pgvector`)** storage (with automatic local **ChromaDB** fallback when `DATABASE_URL` is unset).
* **Academic-Aware PDF Chunking:** Extracts text page-by-page using **PyMuPDF** and automatically truncates trailing `References` / `Bibliography` sections so citation lists do not dilute semantic retrieval.
* **Balanced Multi-Paper Synthesis:** Supports per-paper top-$k$ retrieval (`ROW_NUMBER() OVER (PARTITION BY source ...)`), paper-level checkbox filtering, and conversational follow-up query rewriting.
* **Live Streaming & Math Rendering:** Streams responses token-by-token over NDJSON with full **KaTeX** rendering for inline (`$...$`) and display (`$$...$$`) equations, plus clickable page citations (`[paper.pdf p.X]`).
* **One-Click Academic Exports:**
  * **Copy Markdown** for notes and documentation
  * **Copy LaTeX** to export comparison tables as Overleaf-ready `booktabs` / `tabularx` code
  * **Export Notes (.md)** to download the full Q&A session with page citations
* **Hybrid API Key Model:** Works immediately out of the box via a per-IP rate-limited shared server key, or with unlimited usage when users paste their own free Google AI Studio key (stored strictly in the browser's `localStorage`).
* **Resilient Gemini Inference:** Includes automatic exponential-backoff retries for transient `429`/`503` API demand spikes and optional fallback model routing (`FALLBACK_MODEL`).

---

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Backend** | Python 3, FastAPI, Uvicorn |
| **LLM & Embeddings** | Google GenAI SDK (`gemini-3.8-flash`, `gemini-embedding-001`) |
| **Vector Storage** | Neon PostgreSQL + `pgvector` (cloud) / ChromaDB (local fallback) |
| **PDF Parsing** | PyMuPDF (`pymupdf`) |
| **Frontend** | Vanilla HTML/CSS/JS, `marked.js`, `DOMPurify`, `KaTeX` |
| **Hosting** | Render (Web Service) + Neon (Serverless Postgres) |

---

## Student Quick-Start (Live Web App)

1. Open **[https://literature-review-rag.onrender.com](https://literature-review-rag.onrender.com)** *(free-tier cold starts may take ~50 seconds if the server has been idle)*.
2. Click **+ Upload PDF** to add one or more research papers (up to 25 MB per PDF) into your private workspace.
3. Click a starter prompt or ask your own question across all selected papers.
   * *Tip:* Increase **Chunks / paper** from `4` to `6–8` for broad multi-part questions (such as extracting both equations and evaluation metrics from a long paper).
4. Optional: Click **Get free key ↗** to generate a free Google AI Studio key and paste it into the top bar to bypass daily shared-key limits.
5. Export comparison tables with **Copy LaTeX** or save your session using **Export Notes (.md)**.

---

## Local Development Setup

### 1. Clone and Create a Virtual Environment

```bash
git clone [https://github.com/soikot-22/Literature-Review-Rag.git](https://github.com/soikot-22/Literature-Review-Rag.git)
cd Literature-Review-Rag
python -m venv venv