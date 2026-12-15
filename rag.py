"""Fast, multi-user RAG pipeline: PyMuPDF -> chunks -> Gemini -> Chroma -> streamed answers."""
from dotenv import load_dotenv
load_dotenv()

from collections import Counter
import os
import re
import time
from pathlib import Path

import chromadb
from google import genai
from google.genai import errors, types
import pymupdf

EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")
GEN_MODEL = os.getenv("GEN_MODEL", "gemini-3.8-flash")
FALLBACK_MODEL = os.getenv("FALLBACK_MODEL", "").strip()
DB_PATH = os.getenv("DB_PATH", "chroma_db")

_default_client = None
_db = None

REF_HEADING_RE = re.compile(r"(?im)^\s*(?:\d+\.?\s*)?(?:references|bibliography)\s*$")


def sanitize_collection(name: str) -> str:
    """Ensure collection/workspace names meet ChromaDB naming constraints."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "", (name or "").strip())[:48]
    if len(cleaned) < 3 or not cleaned[0].isalnum():
        cleaned = f"ws_{cleaned or 'default'}"
    if not cleaned[-1].isalnum():
        cleaned = f"{cleaned}0"
    return cleaned


def get_db():
    """Reuse one PersistentClient instead of reopening SQLite/HNSW on every request."""
    global _db
    if _db is None:
        _db = chromadb.PersistentClient(path=DB_PATH)
    return _db


def get_client(api_key: str | None = None):
    """Use the student's API key if provided, otherwise fall back to server GEMINI_API_KEY."""
    global _default_client
    key = (api_key or "").strip()
    if key:
        return genai.Client(api_key=key)
    if _default_client is None:
        if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
            raise ValueError(
                "No Gemini API key configured. Paste your free Google AI Studio key in the top bar."
            )
        _default_client = genai.Client()
    return _default_client


def get_collection(name: str):
    return get_db().get_or_create_collection(
        sanitize_collection(name),
        metadata={"hnsw:space": "cosine"},
    )


def list_papers(collection: str = "docs") -> dict[str, int]:
    col = get_collection(collection)
    metas = col.get(include=["metadatas"])["metadatas"] or []
    counts = Counter(m["source"] for m in metas if m and "source" in m)
    return {p: counts[p] for p in sorted(counts.keys())}


def delete_paper(filename: str, collection: str = "docs") -> None:
    col = get_collection(collection)
    col.delete(where={"source": filename})


def chunk_text(text: str, size: int = 1400, overlap: int = 200):
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    text = " ".join(text.split())
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start:start + size])
        if start + size >= len(text):
            break
        start += size - overlap
    return chunks


def load_pdf(path: Path, strip_references: bool = True):
    """Extract (page_no, text) using PyMuPDF and stop at the References section."""
    pages = []
    with pymupdf.open(str(path)) as doc:
        total_pages = len(doc)
        for i, page in enumerate(doc):
            page_no = i + 1
            text = page.get_text("text") or ""
            if strip_references and page_no > total_pages * 0.5:
                m = REF_HEADING_RE.search(text)
                if m:
                    before = text[:m.start()].strip()
                    if before:
                        pages.append((page_no, before))
                    break
            pages.append((page_no, text))
    return pages


def embed(texts: list[str], task_type: str, api_key: str | None = None):
    """Batch up to 100 chunks per call with zero forced sleep; back off only on 429."""
    client = get_client(api_key)
    vectors = []
    batch = 100
    for i in range(0, len(texts), batch):
        part = texts[i:i + batch]
        for attempt in range(4):
            try:
                resp = client.models.embed_content(
                    model=EMBED_MODEL,
                    contents=part,
                    config=types.EmbedContentConfig(task_type=task_type),
                )
                vectors.extend(e.values for e in resp.embeddings)
                break
            except errors.ClientError as e:
                if getattr(e, "code", None) == 429 and attempt < 3:
                    time.sleep(15 * (attempt + 1))
                else:
                    raise
    return vectors


def existing_ids(col, ids: list[str]):
    found = set()
    for i in range(0, len(ids), 500):
        found.update(col.get(ids=ids[i:i + 500])["ids"])
    return found


def ingest_pdf(
    pdf_path,
    collection: str = "docs",
    chunk_size: int = 1400,
    overlap: int = 200,
    api_key: str | None = None,
):
    pdf = Path(pdf_path)
    col = get_collection(collection)
    ids, docs, metas = [], [], []
    for page_no, text in load_pdf(pdf):
        for j, chunk in enumerate(chunk_text(text, chunk_size, overlap)):
            ids.append(f"{pdf.name}-p{page_no}-c{j}")
            docs.append(chunk)
            metas.append({"source": pdf.name, "page": page_no})
    if not docs:
        return {"filename": pdf.name, "chunks": 0, "new_chunks": 0}

    have = existing_ids(col, ids)
    todo = [i for i, _id in enumerate(ids) if _id not in have]
    for start in range(0, len(todo), 100):
        part = todo[start:start + 100]
        col.upsert(
            ids=[ids[i] for i in part],
            documents=[docs[i] for i in part],
            embeddings=embed([docs[i] for i in part], "RETRIEVAL_DOCUMENT", api_key=api_key),
            metadatas=[metas[i] for i in part],
        )
    return {"filename": pdf.name, "chunks": len(docs), "new_chunks": len(todo)}


def ingest(pdf_dir, collection="docs", chunk_size=1400, overlap=200):
    total = 0
    for pdf in sorted(Path(pdf_dir).glob("*.pdf")):
        total += ingest_pdf(pdf, collection=collection, chunk_size=chunk_size, overlap=overlap)["new_chunks"]
    return total


def _source_where(allowed_sources):
    if not allowed_sources:
        return None
    if len(allowed_sources) == 1:
        return {"source": allowed_sources[0]}
    return {"source": {"$in": allowed_sources}}


def _format_history(history, max_turns=4, max_chars=1200):
    lines = []
    for msg in (history or [])[-max_turns:]:
        role = "User" if msg.get("role") == "user" else "Assistant"
        content = (msg.get("content") or "").strip()
        if len(content) > max_chars:
            content = content[:max_chars] + "..."
        if content:
            lines.append(f"{role}: {content}")
    return "\n".join(lines)


REWRITE_PROMPT = """Rewrite the follow-up question into a concise standalone search query for academic PDFs.
Resolve pronouns/references using the conversation history. Return ONLY the query.

History:
{history}

Follow-up: {question}
Query:"""


def contextualize_query(question, history, api_key: str | None = None):
    hist_text = _format_history(history, max_turns=4, max_chars=800)
    if not hist_text:
        return question
    try:
        resp = get_client(api_key).models.generate_content(
            model=GEN_MODEL,
            contents=REWRITE_PROMPT.format(history=hist_text, question=question),
        )
        return (resp.text or "").strip().strip('"').strip("'") or question
    except Exception:
        return question


def retrieve(question, collection="docs", k=4, per_paper=True, sources=None, api_key: str | None = None):
    col = get_collection(collection)
    if col.count() == 0:
        return []

    source_counts = list_papers(collection)
    if sources is not None:
        selected = set(sources)
        source_counts = {s: c for s, c in source_counts.items() if s in selected}
    if not source_counts:
        return []

    allowed_sources = sorted(source_counts.keys())
    matching_total = sum(source_counts.values())
    where_filter = _source_where(allowed_sources) if sources is not None else None
    q_vec = embed([question], "RETRIEVAL_QUERY", api_key=api_key)[0]

    if not per_paper:
        kwargs = {
            "query_embeddings": [q_vec],
            "n_results": min(k, matching_total),
            "include": ["documents", "metadatas", "distances"],
        }
        if where_filter:
            kwargs["where"] = where_filter
        res = col.query(**kwargs)
        return [
            {"text": d, "source": m["source"], "page": m["page"], "distance": dist}
            for d, m, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
        ]

    hits = []
    for src in allowed_sources:
        res = col.query(
            query_embeddings=[q_vec],
            n_results=min(k, source_counts[src]),
            where={"source": src},
            include=["documents", "metadatas", "distances"],
        )
        for d, m, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
            hits.append({"text": d, "source": m["source"], "page": m["page"], "distance": dist})

    return sorted(hits, key=lambda h: h["distance"])


PROMPT = """Answer the question using ONLY the retrieved context below (and already-cited details in the conversation history when the user asks to reformat, merge, or expand a prior answer).
Synthesize across all provided papers when relevant. If a detail is missing from the retrieved excerpts, explicitly state that it is not specified in the provided excerpts rather than guessing.
Cite sources like [file.pdf p.3].
{history_section}
Retrieved Context:
{context}

Question: {question}
Answer:"""


def _build_prompt(question, collection, k, per_paper, sources, history, api_key):
    search_query = contextualize_query(question, history, api_key=api_key) if history else question
    hits = retrieve(search_query, collection, k, per_paper=per_paper, sources=sources, api_key=api_key)
    if not hits:
        return None, [], search_query
    ordered = sorted(hits, key=lambda h: (h["source"], h["page"]))
    context = "\n\n".join(f"[{h['source']} p.{h['page']}] {h['text']}" for h in ordered)
    hist_text = _format_history(history, max_turns=4, max_chars=1400)
    history_section = f"\nConversation History:\n{hist_text}\n" if hist_text else ""
    prompt = PROMPT.format(history_section=history_section, context=context, question=question)
    source_list = [{"source": h["source"], "page": h["page"]} for h in ordered]
    return prompt, source_list, search_query

def _candidate_models():
    models = [GEN_MODEL]
    if FALLBACK_MODEL and FALLBACK_MODEL not in models:
        models.append(FALLBACK_MODEL)
    return models


def _empty_workspace_msg(collection: str) -> str:
    if get_collection(collection).count() == 0:
        return (
            "No indexed PDFs were found in this workspace. "
            "If the free server slept after 15 minutes of inactivity, refresh the page and re-upload your PDFs."
        )
    return "No relevant excerpts were found in the selected PDFs."

def answer(question, collection="docs", k=4, per_paper=True, sources=None, history=None, api_key=None):
    prompt, source_list, search_query = _build_prompt(
        question, collection, k, per_paper, sources, history, api_key
    )
    if not prompt:
        return {"answer": _empty_workspace_msg(collection), "sources": [], "search_query": search_query}

    client = get_client(api_key)
    last_err = None
    for model in _candidate_models():
        for attempt in range(3):
            try:
                resp = client.models.generate_content(model=model, contents=prompt)
                return {"answer": resp.text, "sources": source_list, "search_query": search_query}
            except (errors.ClientError, errors.ServerError) as e:
                last_err = e
                if getattr(e, "code", None) in (429, 503) and attempt < 2:
                    time.sleep(2 * (attempt + 1))
                else:
                    break
    raise last_err


def answer_stream(question, collection="docs", k=4, per_paper=True, sources=None, history=None, api_key=None):
    """Yield structured events with automatic retry on transient 503/429 errors."""
    prompt, source_list, search_query = _build_prompt(
        question, collection, k, per_paper, sources, history, api_key
    )
    yield {"type": "meta", "sources": source_list, "search_query": search_query}
    if not prompt:
        yield {"type": "token", "text": _empty_workspace_msg(collection)}
        yield {"type": "done"}
        return

    client = get_client(api_key)
    last_err = None
    for model in _candidate_models():
        for attempt in range(3):
            yielded = False
            try:
                stream = client.models.generate_content_stream(model=model, contents=prompt)
                for chunk in stream:
                    if chunk.text:
                        yielded = True
                        yield {"type": "token", "text": chunk.text}
                yield {"type": "done"}
                return
            except (errors.ClientError, errors.ServerError) as e:
                last_err = e
                if not yielded and getattr(e, "code", None) in (429, 503) and attempt < 2:
                    time.sleep(2 * (attempt + 1))
                else:
                    break

    if getattr(last_err, "code", None) == 503:
        raise RuntimeError("Gemini is temporarily busy (503). Please try again in a few seconds.")
    raise last_err