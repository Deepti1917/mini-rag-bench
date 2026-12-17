import os
import re
import sys
from pathlib import Path

from google import genai

from ingest import load_chunks
from retrievers import BM25Retriever


NOT_FOUND_MSG = "Not found in the provided documents"
DEFAULT_MODEL = "gemini-2.5-flash"


def normalize(text: str) -> str:
    """Collapse whitespace and lowercase for quote verification."""
    return re.sub(r"\s+", " ", text.strip().lower())


def build_prompt(question: str, chunks: list[dict]) -> str:
    context = "\n\n".join(
        f"[{c['doc_name']}, p. {c['page_num']}]\n{c['text']}" for c in chunks
    )
    return (
        "Answer the question using ONLY the provided document chunks.\n"
        'Include a short verbatim quote in double quotes ("...") from the chunk '
        "and a citation in the exact format [doc_name, p. X].\n"
        f'If the chunks do not support an answer, reply with exactly: "{NOT_FOUND_MSG}"\n\n'
        f"Chunks:\n{context}\n\n"
        f"Question: {question}"
    )


def verify_quote(answer: str, chunks: list[dict]) -> tuple[bool, str]:
    """Verify that the quoted text actually appears in the cited chunk."""
    if NOT_FOUND_MSG.lower() in answer.lower():
        return True, "No quote needed (not found)."

    cite_match = re.search(r"\[([^,\[\]]+),\s*p\.\s*(\d+)\]", answer)
    quote_match = re.search(r'"([^"]+)"', answer)
    if not cite_match or not quote_match:
        return False, "Missing required quote or [doc_name, p. X] citation."

    doc_name = cite_match.group(1).strip()
    page_num = int(cite_match.group(2))
    quote = normalize(quote_match.group(1))

    for chunk in chunks:
        if chunk["doc_name"] == doc_name and chunk["page_num"] == page_num:
            if quote in normalize(chunk["text"]):
                return True, f"Quote verified in [{doc_name}, p. {page_num}]."
            return False, f"Quote not found in cited chunk [{doc_name}, p. {page_num}]."

    return False, f"Cited chunk [{doc_name}, p. {page_num}] not in top 3 retrieved chunks."


def answer_question(question: str, retriever: BM25Retriever, client: genai.Client) -> tuple[str, str]:
    top_chunks = retriever.search(question, k=3)
    if not top_chunks:
        return NOT_FOUND_MSG, "No matching chunks retrieved."

    prompt = build_prompt(question, top_chunks)
    response = client.models.generate_content(model=DEFAULT_MODEL, contents=prompt)
    answer = (response.text or "").strip()
    _, status = verify_quote(answer, top_chunks)
    return answer, status


def main() -> None:
    if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
        print("Error: Set GEMINI_API_KEY or GOOGLE_API_KEY in your environment.")
        raise SystemExit(1)

    question = " ".join(sys.argv[1:]).strip() or input("Question: ").strip()
    if not question:
        print("Error: Question cannot be empty.")
        raise SystemExit(1)

    base_dir = Path(__file__).resolve().parent
    chunks = load_chunks(base_dir / "docs")
    retriever = BM25Retriever(chunks)
    client = genai.Client()

    answer, status = answer_question(question, retriever, client)
    print(f"\nAnswer:\n{answer}\n\nVerification: {status}")


if __name__ == "__main__":
    main()
