# Literature Review RAG

[![Live Demo](https://img.shields.io/badge/Live_Demo-Render-0f766e?style=flat-square)](https://literature-review-rag.onrender.com)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![PostgreSQL pgvector](https://img.shields.io/badge/Neon-pgvector-15803d?style=flat-square&logo=postgresql&logoColor=white)](https://neon.tech/)
[![Google Gemini](https://img.shields.io/badge/Google-Gemini_API-4285F4?style=flat-square&logo=googlegemini&logoColor=white)](https://ai.google.dev/)

A fast, multi-user Retrieval-Augmented Generation (RAG) web application for querying, comparing, and synthesizing academic research papers—complete with citation-backed answers, KaTeX math rendering, and Overleaf-ready LaTeX table export.

**Live App:** [https://literature-review-rag.onrender.com](https://literature-review-rag.onrender.com)

---

## Interface Preview

| Warm Paper (Light Mode) | Midnight Slate (Dark Mode) |
| :---: | :---: |
| ![Warm Paper comparison table view](assets/demo-light.jpg) | ![Midnight Slate dark mode view](assets/demo-dark.jpg) |

---

## Key Features

* **Research-Focused Studio UI:** Dual **Warm Paper** (light) and **Midnight Slate** (dark) themes, collapsible paper sidebar (mobile slide-over drawer), full-window drag-and-drop PDF upload with progress tracking, live **Stop** streaming control, and a compact retrieval settings popover.
* **Isolated Persistent Workspaces:** Each browser session automatically gets a private workspace ID (`ws_...`) backed by **Neon PostgreSQL (`pgvector`)** so indexed papers survive server restarts—with automatic local **ChromaDB** fallback when `DATABASE_URL` is unset.
* **Academic-Aware PDF Parsing:** Extracts text page-by-page using **PyMuPDF**, sanitizes NUL/font artifacts, and truncates trailing `References` / `Bibliography` sections so citation lists do not dilute semantic retrieval.
* **Balanced Multi-Paper Synthesis:** Single-query per-paper top-$k$ retrieval (`ROW_NUMBER() OVER (PARTITION BY source ...)`), paper-level checkbox filtering, and conversational follow-up query rewriting.
* **Live Streaming, Math & Compact Citations:** Streams responses over NDJSON with **KaTeX** rendering for inline (`$...$`) and display (`$$...$$`) equations, plus compact hoverable citation badges (`[paper… p.X]`) linking straight to source pages.
* **One-Click Academic Exports:**
  * **Copy Markdown** for notes and documentation
  * **Copy LaTeX** to export comparison tables as Overleaf-ready `booktabs` / `tabularx` code
  * **Export .md** to download the full Q&A session with page citations
* **Hybrid API Key & Fast Failover:** Works immediately via a per-IP rate-limited shared server key, or with unlimited usage using a personal free Google AI Studio key (stored strictly in browser `localStorage`). Automatically fails over to `FALLBACK_MODEL` on `429`/`503` demand spikes.

---

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Backend** | Python 3, FastAPI, Uvicorn |
| **LLM & Embeddings** | Google GenAI SDK (`gemini-3.5-flash-lite` / `gemini-3.8-flash`, `gemini-embedding-001`) |
| **Vector Storage** | Neon PostgreSQL + `pgvector` (cloud) / ChromaDB (local fallback) |
| **PDF Parsing** | PyMuPDF (`pymupdf`) |
| **Frontend** | Vanilla HTML/CSS/JS, `marked.js`, `DOMPurify`, `KaTeX` |
| **Hosting** | Render (Web Service) + Neon (Serverless Postgres) |

---

## Quick Start (Live Web App)

1. Open **[https://literature-review-rag.onrender.com](https://literature-review-rag.onrender.com)** *(free-tier cold starts may take ~50 seconds if idle)*.
2. Click **Upload PDFs** or drag and drop research papers anywhere on the page (up to 25 MB per PDF).
3. Click a starter prompt or ask your own question across all selected papers.
   * *Tip:* Open the retrieval settings button (`4 / paper · Balanced`) and raise chunks to `6–8` for broad questions combining equations, methods, and metrics.
4. Optional: Paste a free Google AI Studio key in the sidebar (**Get free key ↗**) to bypass shared daily limits.
5. Export tables with **Copy LaTeX** or save the whole thread with **Export .md**.

---

## Local Development Setup

### 1. Clone and Create a Virtual Environment

```bash
git clone [https://github.com/soikot-22/Literature-Review-Rag.git](https://github.com/soikot-22/Literature-Review-Rag.git)
cd Literature-Review-Rag
python -m venv venv