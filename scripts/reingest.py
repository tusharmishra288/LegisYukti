"""
Re-ingest docs/*.pdf into a NEW Qdrant collection (blue/green), so the live app keeps
serving from the old one until the new one passes Stage 1.

    git lfs pull --include "docs/*.pdf"
    QDRANT_COLLECTION=indian_legal_library_v2 python -m scripts.reingest
    QDRANT_COLLECTION=indian_legal_library_v2 python -m eval.core.validate_goldens
    QDRANT_COLLECTION=indian_legal_library_v2 python -m eval.core.check_index --pdf
    # all green -> set QDRANT_COLLECTION=indian_legal_library_v2 in .env and the HF Space settings

Interrupted (network, Ctrl-C)? Re-run with --continue (and without --fresh-md):
    QDRANT_COLLECTION=indian_legal_library_v2 python -m scripts.reingest --continue

--fresh-md re-converts the PDFs instead of reusing scratch/*.md (needed when the
missing text comes from PDF->Markdown conversion, e.g. ISA s.63).
"""
import argparse
import os
import sys

# Ops the Apple-GPU (MPS) backend lacks run on CPU instead of crashing; must be set before torch loads.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

LIVE = "indian_legal_library"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh-md", action="store_true")
    ap.add_argument("--allow-live", action="store_true", help="permit writing into the live collection")
    ap.add_argument("--continue", dest="cont", action="store_true",
                    help="finish an interrupted run into the same collection (point ids are deterministic, "
                         "so re-uploaded chunks overwrite rather than duplicate; converted Markdown is reused)")
    a = ap.parse_args()

    target = os.getenv("QDRANT_COLLECTION", LIVE)
    if target == LIVE and not a.allow_live:
        sys.exit(f"Refusing to ingest into the live collection '{LIVE}'. Set QDRANT_COLLECTION to a new name.")

    from src.config import DOCS_DIR, SCRATCH_DIR
    from src.engine import get_vector_store
    from src.processor import run_ingestion_pipeline

    if a.fresh_md:
        for pdf in DOCS_DIR.glob("*.pdf"):
            md = SCRATCH_DIR / f"{pdf.stem}.md"
            if md.exists():
                md.unlink()
    vs = get_vector_store()              # creates the collection + payload indexes if missing
    if vs.client.get_collection(target).points_count and not a.cont:
        sys.exit(f"Collection '{target}' already has points. Use a fresh name, or --continue an interrupted run.")
    run_ingestion_pipeline(vs)
    print(f"done: {vs.client.get_collection(target).points_count} points in '{target}'")


if __name__ == "__main__":
    main()
