"""
Week 6 - Day 3 (Second Half): Chunk metadata + stable IDs for upserts
Setup:
    pip install pymupdf python-docx qdrant-client sentence-transformers
Usage:
    1. Put your PDF/DOCX/TXT files in ./docs  (e.g. docs/policy.pdf)
    2. python week6_day3_second_half.py
"""
import hashlib
import json
import re
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import fitz  # PyMuPDF
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, FieldCondition, Filter, FilterSelector, MatchValue,
    PointStruct, VectorParams,
)
from sentence_transformers import SentenceTransformer

DOCS_DIR = Path("docs")
JSONL_PATH = Path("chunks.jsonl")
HASH_STORE = Path("file_hashes.json")
COLLECTION = "chunks"
NAMESPACE = uuid.UUID("12345678-1234-5678-1234-567812345678")  # fixed -> stable ids
CHUNK_WORDS = 120

model = SentenceTransformer("all-MiniLM-L6-v2")
DIM = model.get_sentence_embedding_dimension()


# ---------------------------------------------------------------- Task 1
def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def split_words(text, size=CHUNK_WORDS):
    words = text.split()
    for i in range(0, len(words), size):
        yield " ".join(words[i:i + size])


def extract_pdf_sections(path):
    """Yield (page_no, heading, text). Heading = line with font size clearly
    above the document's body size (found via get_text('dict'))."""
    doc = fitz.open(path)
    sizes = Counter()
    for page in doc:
        for b in page.get_text("dict")["blocks"]:
            for l in b.get("lines", []):
                for s in l["spans"]:
                    sizes[round(s["size"])] += len(s["text"])
    body = sizes.most_common(1)[0][0]

    heading = "Introduction"
    for pno, page in enumerate(doc, start=1):
        buf = []
        for b in page.get_text("dict")["blocks"]:
            for l in b.get("lines", []):
                text = "".join(s["text"] for s in l["spans"]).strip()
                if not text:
                    continue
                size = max(s["size"] for s in l["spans"])
                is_bold = any(s["flags"] & 16 for s in l["spans"])
                if size >= body + 2 or (is_bold and size > body and len(text) < 80):
                    if buf:
                        yield pno, heading, " ".join(buf)
                        buf = []
                    heading = text
                else:
                    buf.append(text)
        if buf:
            yield pno, heading, " ".join(buf)


def extract_docx_sections(path):
    from docx import Document
    heading, buf = "Introduction", []
    for p in Document(path).paragraphs:
        if p.style.name.lower().startswith("heading"):
            if buf:
                yield 1, heading, " ".join(buf)
                buf = []
            heading = p.text.strip()
        elif p.text.strip():
            buf.append(p.text.strip())
    if buf:
        yield 1, heading, " ".join(buf)


def extract_txt_sections(path):
    """Markdown '#' headings if present, otherwise one section."""
    heading, buf = "Introduction", []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        m = re.match(r"^#{1,6}\s+(.*)", line)
        if m:
            if buf:
                yield 1, heading, " ".join(buf)
                buf = []
            heading = m.group(1).strip()
        elif line.strip():
            buf.append(line.strip())
    if buf:
        yield 1, heading, " ".join(buf)


EXTRACTORS = {
    ".pdf": ("PDF", extract_pdf_sections),
    ".docx": ("Word", extract_docx_sections),
    ".txt": ("TXT", extract_txt_sections),
    ".md": ("TXT", extract_txt_sections),
}


def build_chunks(path):
    path = Path(path)
    doc_type, extractor = EXTRACTORS[path.suffix.lower()]
    created = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).date().isoformat()
    ingested = now_iso()
    chunks, idx = [], 0
    for page, heading, text in extractor(path):
        for piece in split_words(text):
            chunks.append({
                "text": piece,
                "source": path.name,
                "page": page,
                "section": heading,
                "created_date": created,
                "chunk_index": idx,
                "word_count": len(piece.split()),
                "doc_type": doc_type,
                "ingested_at": ingested,
            })
            idx += 1
    return chunks


def save_jsonl(chunks, path=JSONL_PATH):
    with open(path, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")


def describe_chunk(chunk):
    """-> 'policy.pdf, page 4, Leave Policy'"""
    return f"{chunk['source']}, page {chunk['page']}, {chunk['section']}"


# ---------------------------------------------------------------- Task 2
def stable_id(chunk):
    """Same source/page/index -> same UUID on every run."""
    return str(uuid.uuid5(NAMESPACE, f"{chunk['source']}:{chunk['page']}:{chunk['chunk_index']}"))


def content_hash(chunk):
    return hashlib.sha256(chunk["text"].encode("utf-8")).hexdigest()


def get_client():
    client = QdrantClient(":memory:")  # swap for QdrantClient(url=...) if you use a server
    client.create_collection(COLLECTION, vectors_config=VectorParams(size=DIM, distance=Distance.COSINE))
    return client


def count(client):
    return client.count(COLLECTION, exact=True).count


def existing_hashes(client, source):
    """{point_id: content_hash} for one source file."""
    out, offset = {}, None
    flt = Filter(must=[FieldCondition(key="source", match=MatchValue(value=source))])
    while True:
        pts, offset = client.scroll(COLLECTION, scroll_filter=flt, limit=256,
                                    offset=offset, with_payload=["content_hash"])
        out.update({str(p.id): p.payload.get("content_hash") for p in pts})
        if offset is None:
            break
    return out


def index_chunks(client, chunks):
    """Incremental upsert. Only new/changed chunks are embedded + written.
    Returns number of chunks (re)written."""
    if not chunks:
        return 0
    old = existing_hashes(client, chunks[0]["source"])
    todo = []
    for c in chunks:
        c["content_hash"] = content_hash(c)
        pid = stable_id(c)
        if old.get(pid) != c["content_hash"]:
            todo.append((pid, c))
    if todo:
        vectors = model.encode([c["text"] for _, c in todo])
        client.upsert(COLLECTION, points=[
            PointStruct(id=pid, vector=v.tolist(), payload=c)
            for (pid, c), v in zip(todo, vectors)
        ])
    # drop leftovers if the file got shorter
    new_ids = {stable_id(c) for c in chunks}
    stale = [i for i in old if i not in new_ids]
    if stale:
        client.delete(COLLECTION, points_selector=stale)
    return len(todo)


def delete_by_source(client, source):
    client.delete(COLLECTION, points_selector=FilterSelector(
        filter=Filter(must=[FieldCondition(key="source", match=MatchValue(value=source))])))


# ---------------------------------------------------------------- Bonus
def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def index_folder_skip_unchanged(client, folder=DOCS_DIR):
    store = json.loads(HASH_STORE.read_text()) if HASH_STORE.exists() else {}
    for p in sorted(Path(folder).iterdir()):
        if p.suffix.lower() not in EXTRACTORS:
            continue
        h = file_hash(p)
        if store.get(p.name) == h:
            print(f"  SKIP (hash unchanged): {p.name}")
            continue
        n = index_chunks(client, build_chunks(p))
        store[p.name] = h
        print(f"  INDEXED {p.name}: {n} chunk(s) written")
    HASH_STORE.write_text(json.dumps(store, indent=2))


# ---------------------------------------------------------------- Demo
if __name__ == "__main__":
    files = [p for p in sorted(DOCS_DIR.iterdir()) if p.suffix.lower() in EXTRACTORS]
    main_file = files[0]
    print(f"Main demo file: {main_file.name}\n")

    # ----- Task 1
    chunks = build_chunks(main_file)
    save_jsonl(chunks)
    print(f"Saved {len(chunks)} chunks to {JSONL_PATH}\n3 examples:")
    for c in chunks[:3]:
        print(json.dumps(c, ensure_ascii=False, indent=2))
        print("  citation ->", describe_chunk(c), "\n")

    # ----- Task 2
    client = get_client()

    index_chunks(client, build_chunks(main_file))
    run1 = count(client)

    index_chunks(client, build_chunks(main_file))          # no change
    run2 = count(client)

    # simulate editing one paragraph (change the text of a few chunks in memory)
    edited = build_chunks(main_file)
    for c in edited[5:8]:
        c["text"] += " This paragraph was edited for the demo."
    replaced = index_chunks(client, edited)
    run3 = count(client)
    print(f"Run 1: {run1} points | Run 2 (no change): {run2} | "
          f"Run 3 (1 edit): {run3}, {replaced} replaced\n")

    # delete a removed file by source filter
    before = count(client)
    delete_by_source(client, main_file.name)
    print(f"Delete by source '{main_file.name}': {before} -> {count(client)} points\n")

    # ----- Bonus
    print("Bonus: file-hash skip")
    HASH_STORE.unlink(missing_ok=True)
    client = get_client()
    print(" first pass:")
    index_folder_skip_unchanged(client)
    print(" second pass (nothing changed):")
    index_folder_skip_unchanged(client)

    print("""
Why random ids create duplicates on re-indexing:
1. A random id (uuid4) is new on every run, so the same chunk gets a different id each time.
2. The database sees a new id, so it inserts a new point instead of updating the old one.
3. Re-indexing the same file therefore doubles the points: old copies stay, new copies are added.
4. Search then returns duplicate/stale results; stable ids (uuid5 of source:page:index) make upsert overwrite.""")
