# RAG demo: ask questions about research papers

A small retrieval-augmented generation (RAG) pipeline built with Python, Gemini, Chroma and FastAPI.
It answers questions from a folder of PDFs and cites the file and page of every source.

## How it works
1. `ingest.py` reads each PDF page by page and splits it into overlapping chunks.
2. Each chunk is embedded with Gemini and stored in a local Chroma vector database.
3. For a question, the top matching chunks are retrieved by cosine similarity.
4. Gemini answers using only those chunks, and says so when the answer is not in them.

## Run it
```bash
pip install -r requirements.txt
export GEMINI_API_KEY=your_key        # Windows PowerShell: $env:GEMINI_API_KEY="your_key"
python ingest.py docs/                # put your PDFs in docs/
uvicorn api:app --reload              # then open http://127.0.0.1:8000/docs and try POST /ask
```
Model names can be changed with the `EMBED_MODEL` and `GEN_MODEL` environment variables.

## Evaluation
`eval.py` checks how often the correct chunk appears in the top 3 results for different chunk sizes,
using the questions in `questions.json`.

| Chunk size | Hit@3 |
|---|---|
| 400 | (fill in) |
| 800 | (fill in) |
| 1200 | (fill in) |

## Limitations
- Character-based chunking, not sentence-aware.
- No reranking and no conversation memory.
- Evaluation measures retrieval only, not answer quality.
