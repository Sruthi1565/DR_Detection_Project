import json
import logging
import os
from functools import lru_cache

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


LOGGER = logging.getLogger(__name__)
KNOWLEDGE_PATH = os.path.join(os.path.dirname(__file__), "knowledge_base.json")
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def _load_semantic_model(model_name):
    """Prefer cached weights, then download once when the model is absent."""
    from sentence_transformers import SentenceTransformer

    try:
        return SentenceTransformer(model_name, local_files_only=True)
    except OSError:
        return SentenceTransformer(model_name)


class KnowledgeRetriever:
    """Hybrid semantic, keyword, and scan-stage retrieval for DR references."""

    def __init__(
        self,
        knowledge_path=KNOWLEDGE_PATH,
        semantic_model_name=DEFAULT_EMBEDDING_MODEL,
        enable_semantic=True,
        semantic_model=None,
    ):
        with open(knowledge_path, "r", encoding="utf-8") as knowledge_file:
            self.documents = json.load(knowledge_file)

        if not self.documents:
            raise ValueError("The RAG knowledge base is empty")

        self.corpus = [
            " ".join(
                part
                for part in (
                    document.get("title", ""),
                    document.get("category", ""),
                    document.get("text", ""),
                )
                if part
            )
            for document in self.documents
        ]
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        self.document_vectors = self.vectorizer.fit_transform(self.corpus)

        self.semantic_model_name = semantic_model_name
        self.semantic_model = semantic_model
        self.semantic_document_vectors = None
        self.semantic_error = None
        if enable_semantic:
            self._initialize_semantic_retrieval()

    @property
    def semantic_available(self):
        return (
            self.semantic_model is not None
            and self.semantic_document_vectors is not None
        )

    def _initialize_semantic_retrieval(self):
        try:
            if self.semantic_model is None:
                self.semantic_model = _load_semantic_model(self.semantic_model_name)
            self.semantic_document_vectors = self.semantic_model.encode(
                self.corpus,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            self.semantic_error = str(error)
            self.semantic_model = None
            self.semantic_document_vectors = None
            LOGGER.warning(
                "Semantic embeddings unavailable; using keyword retrieval: %s", error
            )

    def _semantic_scores(self, query):
        if not self.semantic_available:
            return np.zeros(len(self.documents), dtype=np.float32)

        try:
            query_vector = self.semantic_model.encode(
                [query],
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )[0]
            scores = np.matmul(self.semantic_document_vectors, query_vector)
            return np.clip(scores, 0.0, 1.0)
        except (OSError, RuntimeError, ValueError) as error:
            LOGGER.warning("Semantic query encoding failed; using keywords: %s", error)
            return np.zeros(len(self.documents), dtype=np.float32)

    def _stage_scores(self, stage):
        if not stage:
            return np.zeros(len(self.documents), dtype=np.float32)

        normalized_stage = stage.strip().lower()
        scores = []
        for document in self.documents:
            stages = [value.lower() for value in document.get("stages", [])]
            if normalized_stage in stages:
                scores.append(1.0)
            elif "all" in stages:
                scores.append(0.25)
            else:
                scores.append(0.0)
        return np.asarray(scores, dtype=np.float32)

    def search(self, query, top_k=3, stage=None, min_score=0.10):
        clean_query = (query or "").strip()
        if not clean_query:
            return []

        query_vector = self.vectorizer.transform([clean_query])
        keyword_scores = cosine_similarity(
            query_vector, self.document_vectors
        ).ravel()
        semantic_scores = self._semantic_scores(clean_query)
        stage_scores = self._stage_scores(stage)

        if self.semantic_available:
            combined_scores = (
                (0.45 * keyword_scores)
                + (0.45 * semantic_scores)
                + (0.10 * stage_scores)
            )
            retrieval_mode = "hybrid"
        else:
            combined_scores = (0.85 * keyword_scores) + (0.15 * stage_scores)
            retrieval_mode = "keyword_fallback"

        ranked_indices = combined_scores.argsort()[::-1]
        results = []
        for index in ranked_indices:
            if len(results) >= max(1, min(top_k, len(combined_scores))):
                break
            if float(combined_scores[index]) < min_score:
                continue

            document = dict(self.documents[int(index)])
            document.update(
                {
                    "score": round(float(combined_scores[index]), 4),
                    "keyword_score": round(float(keyword_scores[index]), 4),
                    "semantic_score": round(float(semantic_scores[index]), 4),
                    "stage_score": round(float(stage_scores[index]), 4),
                    "retrieval_mode": retrieval_mode,
                }
            )
            results.append(document)
        return results


@lru_cache(maxsize=4)
def get_retriever(
    semantic_model_name=DEFAULT_EMBEDDING_MODEL,
    enable_semantic=True,
):
    return KnowledgeRetriever(
        semantic_model_name=semantic_model_name,
        enable_semantic=enable_semantic,
    )
