import re
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


TOKEN_RE = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    """Lowercase regex tokenizer shared by both retrievers."""
    return TOKEN_RE.findall(text.lower())


def _top_k_overlapping(
    chunks: list[dict],
    token_sets: list[set[str]],
    query_tokens: set[str],
    scores,
    k: int,
) -> list[dict]:
    """Return top-k chunks that share at least one token with the query."""
    matching_indices = [
        i for i, doc_tokens in enumerate(token_sets) if query_tokens & doc_tokens
    ]
    matching_indices.sort(key=lambda i: float(scores[i]), reverse=True)
    return [
        {**chunks[i], "score": float(scores[i])}
        for i in matching_indices[:k]
    ]


class BM25Retriever:
    """BM25Okapi retriever over text chunks."""

    def __init__(self, chunks: list[dict]) -> None:
        self.chunks = chunks
        tokenized_docs = [tokenize(c["text"]) for c in chunks]
        self.token_sets = [set(tokens) for tokens in tokenized_docs]
        self.bm25 = BM25Okapi(tokenized_docs) if chunks else None

    def search(self, query: str, k: int = 3) -> list[dict]:
        q_tokens = tokenize(query)
        if not q_tokens or not self.chunks or self.bm25 is None:
            return []
        scores = self.bm25.get_scores(q_tokens)
        return _top_k_overlapping(self.chunks, self.token_sets, set(q_tokens), scores, k)


class TFIDFRetriever:
    """TF-IDF cosine-similarity retriever over text chunks."""

    def __init__(self, chunks: list[dict]) -> None:
        self.chunks = chunks
        self.token_sets = [set(tokenize(c["text"])) for c in chunks]
        self.vectorizer = TfidfVectorizer(
            tokenizer=tokenize,
            token_pattern=None,
            lowercase=False,
        )
        self.matrix = (
            self.vectorizer.fit_transform(c["text"] for c in chunks)
            if chunks
            else None
        )

    def search(self, query: str, k: int = 3) -> list[dict]:
        q_tokens = tokenize(query)
        if not q_tokens or not self.chunks or self.matrix is None:
            return []
        q_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self.matrix).ravel()
        return _top_k_overlapping(self.chunks, self.token_sets, set(q_tokens), scores, k)
