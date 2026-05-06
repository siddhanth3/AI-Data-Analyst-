"""
vector_store.py - Free Local Few-Shot Retrieval (No API Required)
=================================================================
Uses TF-IDF keyword similarity instead of embeddings.
Works 100% offline — no OpenAI or Groq API calls for retrieval.
Falls back to returning all examples if sklearn is unavailable.
"""

import pickle
from pathlib import Path
from typing import Optional

from config import config


class VectorStore:
    """
    Local keyword-based similarity store for few-shot SQL retrieval.
    Uses TF-IDF cosine similarity — no embedding API needed.
    """

    def __init__(self, store_path: Optional[Path] = None):
        self.store_path = store_path or config.VECTOR_STORE_PATH
        self.store_path.mkdir(parents=True, exist_ok=True)
        self._documents: list[dict] = []
        self._vectorizer = None
        self._matrix = None

    # ── Index Building ────────────────────────────────────────────────────────

    def build_from_examples(self, examples: list[dict]):
        """
        Build TF-IDF index from a list of {question, sql} dicts.
        Completely free — runs locally with scikit-learn.
        """
        self._documents = examples
        self._fit_tfidf()

    def _fit_tfidf(self):
        """Fit TF-IDF vectorizer on all document question texts."""
        if not self._documents:
            return
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            texts = [d.get("question", d.get("text", "")) for d in self._documents]
            self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
            self._matrix = self._vectorizer.fit_transform(texts)
        except ImportError:
            # scikit-learn not installed — just use all examples
            self._vectorizer = None
            self._matrix = None

    def add_document(self, text: str, metadata: dict):
        """Add a single document and re-fit the index."""
        self._documents.append({"text": text, **metadata})
        self._fit_tfidf()

    # ── Retrieval ─────────────────────────────────────────────────────────────

    def retrieve(self, query: str, k: int = 3) -> list[dict]:
        """
        Retrieve k most relevant documents using TF-IDF cosine similarity.
        Falls back to first-k if sklearn unavailable.
        """
        if not self._documents:
            return []

        if self._vectorizer is None or self._matrix is None:
            return self._documents[:k]

        try:
            from sklearn.metrics.pairwise import cosine_similarity
            import numpy as np

            query_vec = self._vectorizer.transform([query])
            scores = cosine_similarity(query_vec, self._matrix).flatten()
            top_indices = scores.argsort()[::-1][:k]

            results = []
            for idx in top_indices:
                doc = self._documents[idx].copy()
                doc["similarity"] = round(float(scores[idx]), 4)
                results.append(doc)
            return results
        except Exception:
            return self._documents[:k]

    def retrieve_few_shots(self, query: str, k: int = 3) -> str:
        """
        Retrieve relevant few-shot SQL examples and format as prompt text.
        """
        docs = self.retrieve(query, k=k)
        if not docs:
            return ""

        lines = ["## Relevant SQL Examples:"]
        for i, doc in enumerate(docs, 1):
            question = doc.get("question", doc.get("text", ""))
            sql = doc.get("sql", "")
            if sql:
                lines.append(f"\n### Example {i}")
                lines.append(f"Question: {question}")
                lines.append(f"SQL: {sql}")
        return "\n".join(lines)

    # ── Persistence ───────────────────────────────────────────────────────────

    def _save(self):
        """Save index to disk."""
        try:
            with open(self.store_path / "documents.pkl", "wb") as f:
                pickle.dump(self._documents, f)
        except Exception as e:
            print(f"Warning: Could not save vector store: {e}")

    def load(self) -> bool:
        """Load persisted index from disk. Returns True if successful."""
        try:
            docs_path = self.store_path / "documents.pkl"
            if docs_path.exists():
                with open(docs_path, "rb") as f:
                    self._documents = pickle.load(f)
                self._fit_tfidf()
                return True
        except Exception as e:
            print(f"Warning: Could not load vector store: {e}")
        return False

    def record_successful_query(self, question: str, sql: str):
        """Store a successful user query for future few-shot retrieval."""
        self.add_document(
            text=question,
            metadata={"question": question, "sql": sql, "source": "user_history"}
        )
        self._save()

    @property
    def size(self) -> int:
        return len(self._documents)
