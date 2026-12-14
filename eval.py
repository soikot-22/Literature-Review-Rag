"""Measure retrieval quality for different chunk sizes.

questions.json format:
[{"question": "What precision did Faster R-CNN reach?", "must_contain": "79.4"}]
A question is a hit if any of the top-k retrieved chunks contains the `must_contain` text.
Usage: python eval.py docs/
"""
import json
import sys

from rag import get_collection, ingest, retrieve

PDF_DIR = sys.argv[1] if len(sys.argv) > 1 else "docs"
SIZES = [500, 1000]  # each size re-embeds every paper; on the free tier this takes several minutes
K = 3

questions = json.load(open("questions.json", encoding="utf-8"))

print(f"| Chunk size | Hit@{K} |")
print("|---|---|")
for size in SIZES:
    name = f"docs_{size}"
    if get_collection(name).count() == 0:
        ingest(PDF_DIR, name, chunk_size=size, overlap=size // 5)
    hits = 0
    for item in questions:
        chunks = retrieve(item["question"], name, K)
        if any(item["must_contain"].lower() in c["text"].lower() for c in chunks):
            hits += 1
    print(f"| {size} | {hits}/{len(questions)} ({hits / len(questions):.0%}) |")
