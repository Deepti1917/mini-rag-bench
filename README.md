# mini-rag-bench

A minimal, citation-grounded document Q&A tool that benchmarks BM25 against TF-IDF retrieval over local documents.

## Setup

1. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
2. Place 3–5 `.pdf`, `.md`, or `.txt` files in `docs/` and run the extraction check:
   ```powershell
   python ingest.py
   ```
3. Run the retrieval benchmark against `data/eval_set.json`:
   ```powershell
   python evaluate.py
   ```
4. Ask a question with Gemini (`gemini-2.5-flash`) using the top 3 BM25 chunks:
   ```powershell
   $env:GEMINI_API_KEY="your-api-key"
   python generate.py "What maximum password length should verifiers and CSPs permit?"
   ```

## Benchmark Results

Evaluated on 4 PDFs (227 pages, 4 empty pages flagged, 388 chunks of ~300 words with 50-word overlap) and 13 verified questions in `data/eval_set.json`.

### Overall

| Retriever | Recall@1 | Recall@3 | Avg Latency |
|---|---:|---:|---:|
| BM25 | 30.8% | 30.8% | 4.02 ms |
| TF-IDF | 30.8% | 30.8% | 4.48 ms |

### By Question Type

| Type | Count | BM25 R@1 / R@3 | TF-IDF R@1 / R@3 |
|---|---:|---:|---:|
| `exact` | 3 | 66.7% / 66.7% | 66.7% / 66.7% |
| `paraphrased` | 5 | 0.0% / 0.0% | 0.0% / 0.0% |
| `tricky` | 5 | 40.0% / 40.0% | 40.0% / 40.0% |

Disagreements between BM25 and TF-IDF: **None**.

## Takeaways & Limitations

1. **Vocabulary mismatch hurts lexical retrieval:** Both BM25 and TF-IDF scored `66.7%` on `exact` questions but `0.0%` on `paraphrased` questions because they require exact token overlap.
2. **BM25 vs. TF-IDF parity:** Both retrievers hit and missed the exact same questions (`30.8%` Recall@1 and Recall@3, 0 disagreements), with BM25 slightly faster (`4.02 ms` vs. `4.48 ms`).
3. **Limitations:** The benchmark uses a small 13-question set, relies on `pypdf` text extraction without OCR (4 empty pages in `nbsspecialpublication500-120.pdf` were skipped), and uses no dense/semantic embeddings.
