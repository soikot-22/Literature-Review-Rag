from collections import defaultdict
from datetime import date
import json
import os
from pathlib import Path
from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

import rag

BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = (BASE_DIR / "docs").resolve()
INDEX_HTML = BASE_DIR / "index.html"
MAX_PDF_BYTES = 25 * 1024 * 1024  # 25 MB per file

DAILY_SHARED_UPLOADS = int(os.getenv("DAILY_SHARED_UPLOADS", "5"))
DAILY_SHARED_ASKS = int(os.getenv("DAILY_SHARED_ASKS", "20"))

_usage_day = date.today().isoformat()
_usage: dict[tuple[str, str], int] = defaultdict(int)

app = FastAPI(title="Literature Review RAG")


class HistoryMessage(BaseModel):
    role: str
    content: str


class Question(BaseModel):
    question: str
    collection: str = "docs"
    k: int = 4
    per_paper: bool = True
    sources: list[str] | None = None
    history: list[HistoryMessage] = Field(default_factory=list)


def workspace_dir(collection: str) -> Path:
    safe = rag.sanitize_collection(collection)
    if safe == "docs":
        return DOCS_DIR
    return (DOCS_DIR / safe).resolve()


def enforce_shared_limit(request: Request, action: str, api_key: str | None) -> None:
    """Rate-limit shared-key usage per IP; bypass completely when a student supplies their own key."""
    if (api_key or "").strip():
        return
    if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        return

    global _usage_day
    today = date.today().isoformat()
    if _usage_day != today:
        _usage.clear()
        _usage_day = today

    forwarded = request.headers.get("x-forwarded-for", "")
    ip = forwarded.split(",")[0].strip() or (request.client.host if request.client else "unknown")
    limit = DAILY_SHARED_UPLOADS if action == "upload" else DAILY_SHARED_ASKS

    if _usage[(ip, action)] >= limit:
        raise HTTPException(
            status_code=429,
            detail=(
                f"Daily free limit reached ({limit} {action}s/day on the shared key). "
                "Paste your own free Google AI Studio key in the top bar for unlimited use."
            ),
        )
    _usage[(ip, action)] += 1


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(INDEX_HTML)


@app.head("/", include_in_schema=False)
def home_head():
    return Response(status_code=200)


@app.get("/health", include_in_schema=False)
def health():
    return {"status": "ok"}


@app.get("/papers")
def list_papers(collection: str = "docs"):
    counts = rag.list_papers(collection)
    papers = list(counts.keys())
    return {
        "collection": rag.sanitize_collection(collection),
        "count": len(papers),
        "papers": papers,
        "chunks_per_paper": counts,
    }


@app.delete("/papers/{filename}")
def remove_paper(filename: str, collection: str = "docs"):
    clean_name = Path(filename).name
    rag.delete_paper(clean_name, collection=collection)
    ws_dir = workspace_dir(collection)
    pdf_path = (ws_dir / clean_name).resolve()
    if pdf_path.parent == ws_dir and pdf_path.is_file():
        pdf_path.unlink()
    return {"deleted": clean_name}


@app.get("/pdfs/{collection}/{filename}", include_in_schema=False)
def serve_workspace_pdf(collection: str, filename: str):
    ws_dir = workspace_dir(collection)
    clean_name = Path(filename).name
    pdf_path = (ws_dir / clean_name).resolve()
    if pdf_path.parent != ws_dir or pdf_path.suffix.lower() != ".pdf":
        raise HTTPException(status_code=404, detail="PDF not found")
    if not pdf_path.is_file():
        return HTMLResponse(
            f"<div style='font-family:sans-serif;max-width:520px;margin:60px auto;line-height:1.6'>"
            f"<h3>PDF preview expired on free server</h3>"
            f"<p><strong>{clean_name}</strong> is still indexed in Neon so you can keep searching and asking questions. "
            f"If you want to view the original PDF pages directly, re-upload the file in your workspace.</p></div>",
            status_code=404,
        )
    return FileResponse(pdf_path, media_type="application/pdf")


@app.post("/upload")
def upload_pdf(
    request: Request,
    file: UploadFile = File(...),
    collection: str = Form("docs"),
    x_gemini_api_key: str | None = Header(default=None),
):
    enforce_shared_limit(request, "upload", x_gemini_api_key)
    filename = Path(file.filename or "").name
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only .pdf files are supported.")
    data = file.file.read(MAX_PDF_BYTES + 1)
    if len(data) > MAX_PDF_BYTES:
        raise HTTPException(status_code=413, detail="PDF exceeds the 25 MB limit.")

    ws_dir = workspace_dir(collection)
    ws_dir.mkdir(parents=True, exist_ok=True)
    dest = (ws_dir / filename).resolve()
    if dest.parent != ws_dir:
        raise HTTPException(status_code=400, detail="Invalid filename.")
    dest.write_bytes(data)

    try:
        return rag.ingest_pdf(dest, collection=collection, api_key=x_gemini_api_key)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"{type(e).__name__}: {e}")


@app.post("/ask")
def ask(request: Request, q: Question, x_gemini_api_key: str | None = Header(default=None)):
    enforce_shared_limit(request, "ask", x_gemini_api_key)
    try:
        return rag.answer(
            q.question,
            q.collection,
            q.k,
            per_paper=q.per_paper,
            sources=q.sources,
            history=[m.model_dump() for m in q.history],
            api_key=x_gemini_api_key,
        )
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"{type(e).__name__}: {e}")


@app.post("/ask/stream")
def ask_stream(request: Request, q: Question, x_gemini_api_key: str | None = Header(default=None)):
    enforce_shared_limit(request, "ask", x_gemini_api_key)

    def event_stream():
        try:
            for ev in rag.answer_stream(
                q.question,
                q.collection,
                q.k,
                per_paper=q.per_paper,
                sources=q.sources,
                history=[m.model_dump() for m in q.history],
                api_key=x_gemini_api_key,
            ):
                yield json.dumps(ev) + "\n"
        except Exception as e:
            yield json.dumps({"type": "error", "detail": f"{type(e).__name__}: {e}"}) + "\n"

    return StreamingResponse(event_stream(), media_type="application/x-ndjson")