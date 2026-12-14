"""Index a folder of PDFs.  Usage: python ingest.py docs/ --chunk-size 800"""
import argparse

from rag import ingest

parser = argparse.ArgumentParser()
parser.add_argument("pdf_dir")
parser.add_argument("--collection", default="docs")
parser.add_argument("--chunk-size", type=int, default=800)
parser.add_argument("--overlap", type=int, default=150)
args = parser.parse_args()

count = ingest(args.pdf_dir, args.collection, args.chunk_size, args.overlap)
print(f"Done: {count} chunks in collection '{args.collection}'")
