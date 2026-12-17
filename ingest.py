from pathlib import Path
from pypdf import PdfReader


def extract_pages(docs_dir: Path) -> list[dict]:
    """Extract text page by page from PDF, Markdown, and text files."""
    pages = []
    for path in sorted(docs_dir.iterdir()):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            reader = PdfReader(str(path))
            for idx, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                pages.append({"doc_name": path.name, "page_num": idx, "text": text})
        elif suffix in {".md", ".txt"}:
            text = path.read_text(encoding="utf-8", errors="replace")
            pages.append({"doc_name": path.name, "page_num": 1, "text": text})
    return pages


def check_extraction(docs_dir: Path) -> None:
    """Print character counts per page and flag empty pages."""
    pages = extract_pages(docs_dir)
    empty_pages = []
    for p in pages:
        char_count = len(p["text"])
        is_empty = len(p["text"].strip()) == 0
        flag = " [EMPTY]" if is_empty else ""
        print(f"{p['doc_name']} | p. {p['page_num']} | {char_count} chars{flag}")
        if is_empty:
            empty_pages.append((p["doc_name"], p["page_num"]))

    print(f"\nTotal pages: {len(pages)}, Empty pages: {len(empty_pages)}")
    if empty_pages:
        print("Flagged empty pages:", ", ".join(f"{d} p.{n}" for d, n in empty_pages))


def chunk_pages(pages: list[dict], chunk_size: int = 300, overlap: int = 50) -> list[dict]:
    """Split each page into overlapping word chunks without crossing page boundaries."""
    chunks = []
    step = max(1, chunk_size - overlap)
    for page in pages:
        words = page["text"].split()
        if not words:
            continue
        chunk_idx = 1
        for start in range(0, len(words), step):
            end = start + chunk_size
            chunk_words = words[start:end]
            chunks.append(
                {
                    "chunk_id": f"{page['doc_name']}::p{page['page_num']}::c{chunk_idx}",
                    "doc_name": page["doc_name"],
                    "page_num": page["page_num"],
                    "text": " ".join(chunk_words),
                }
            )
            if end >= len(words):
                break
            chunk_idx += 1
    return chunks


def load_chunks(docs_dir: Path, chunk_size: int = 300, overlap: int = 50) -> list[dict]:
    """Extract pages from docs_dir and return word chunks."""
    return chunk_pages(extract_pages(docs_dir), chunk_size=chunk_size, overlap=overlap)


if __name__ == "__main__":
    default_docs = Path(__file__).resolve().parent / "docs"
    check_extraction(default_docs)
    chunks = load_chunks(default_docs)
    print(f"Total chunks: {len(chunks)}")
