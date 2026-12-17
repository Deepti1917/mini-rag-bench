import json
import re
import time
from pathlib import Path

from ingest import load_chunks
from retrievers import BM25Retriever, TFIDFRetriever


def normalize(text: str) -> str:
    """Collapse whitespace and lowercase for phrase matching."""
    return re.sub(r"\s+", " ", text.strip().lower())


def is_hit(chunk: dict, item: dict) -> bool:
    """Return True if chunk matches expected doc, page, and normalized phrase."""
    return (
        chunk["doc_name"] == item["expected_doc"]
        and chunk["page_num"] == item["expected_page"]
        and normalize(item["expected_phrase"]) in normalize(chunk["text"])
    )


def verify_phrases(chunks: list[dict], eval_set: list[dict]) -> None:
    """Ensure every expected_phrase in eval_set exists in at least one chunk."""
    missing = [
        (i, item["expected_doc"], item["expected_page"], item["expected_phrase"])
        for i, item in enumerate(eval_set, 1)
        if not any(is_hit(c, item) for c in chunks)
    ]
    if missing:
        print("Missing expected phrases in chunks:")
        for row in missing:
            print(" ", row)
        raise SystemExit(1)
    print(f"Phrase check passed: all {len(eval_set)} phrases found in chunks.\n")


def evaluate_retriever(retriever, eval_set: list[dict]) -> list[dict]:
    """Run all questions against a retriever and record hits and latency."""
    records = []
    for item in eval_set:
        t0 = time.perf_counter()
        results = retriever.search(item["question"], k=3)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        hit1 = bool(results) and is_hit(results[0], item)
        hit3 = any(is_hit(c, item) for c in results[:3])
        records.append(
            {
                "question": item["question"],
                "type": item["type"],
                "hit1": hit1,
                "hit3": hit3,
                "latency_ms": latency_ms,
            }
        )
    return records


def summarize(records: list[dict]) -> tuple[float, float, float]:
    n = len(records)
    r1 = sum(r["hit1"] for r in records) / n if n else 0.0
    r3 = sum(r["hit3"] for r in records) / n if n else 0.0
    avg_ms = sum(r["latency_ms"] for r in records) / n if n else 0.0
    return r1, r3, avg_ms


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    chunks = load_chunks(base_dir / "docs")
    eval_set = json.loads((base_dir / "data" / "eval_set.json").read_text(encoding="utf-8"))

    verify_phrases(chunks, eval_set)

    retrievers = {
        "BM25": BM25Retriever(chunks),
        "TF-IDF": TFIDFRetriever(chunks),
    }
    all_records = {name: evaluate_retriever(ret, eval_set) for name, ret in retrievers.items()}

    print("=== Overall Results ===")
    print(f"{'Retriever':<10} {'Recall@1':>10} {'Recall@3':>10} {'Avg Latency':>14}")
    for name, recs in all_records.items():
        r1, r3, avg_ms = summarize(recs)
        print(f"{name:<10} {r1:>9.1%} {r3:>9.1%} {avg_ms:>11.2f} ms")

    print("\n=== Results by Question Type ===")
    types = sorted({item["type"] for item in eval_set})
    for qtype in types:
        print(f"\nType: {qtype}")
        for name, recs in all_records.items():
            sub = [r for r in recs if r["type"] == qtype]
            r1, r3, _ = summarize(sub)
            print(f"  {name:<8} (n={len(sub):<2}): Recall@1={r1:.1%}, Recall@3={r3:.1%}")

    print("\n=== Disagreements ===")
    disagreements = 0
    for bm, tf in zip(all_records["BM25"], all_records["TF-IDF"]):
        if (bm["hit1"], bm["hit3"]) != (tf["hit1"], tf["hit3"]):
            disagreements += 1
            print(
                f"- [{bm['type']}] {bm['question']}\n"
                f"    BM25: R@1={bm['hit1']}, R@3={bm['hit3']} | "
                f"TF-IDF: R@1={tf['hit1']}, R@3={tf['hit3']}"
            )
    if not disagreements:
        print("None")


if __name__ == "__main__":
    main()
