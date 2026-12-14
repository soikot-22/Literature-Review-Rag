import json
from pathlib import Path
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

import rag

BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = (BASE_DIR / "docs").resolve()
INDEX_HTML = BASE_DIR / "index.html"
MAX_PDF_BYTES = 25 * 1024 * 1024  # 25 MB per file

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


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(INDEX_HTML)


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
    pdf_path = (ws_dir / Path(filename).name).resolve()
    if pdf_path.parent != ws_dir or pdf_path.suffix.lower() != ".pdf" or not pdf_path.is_file():
        raise HTTPException(status_code=404, detail="PDF not found")
    return FileResponse(pdf_path, media_type="application/pdf")


@app.post("/upload")
def upload_pdf(
    file: UploadFile = File(...),
    collection: str = Form("docs"),
    x_gemini_api_key: str | None = Header(default=None),
):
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
def ask(q: Question, x_gemini_api_key: str | None = Header(default=None)):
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
def ask_stream(q: Question, x_gemini_api_key: str | None = Header(default=None)):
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