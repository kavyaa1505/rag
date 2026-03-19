import os
import pickle
from collections import defaultdict
from typing import List, Dict, Optional

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


class VectorStore:
    def __init__(
        self,
        index_path: str,
        model_name: str = "all-MiniLM-L6-v2",
    ):
        self.index_path = index_path
        self.model = SentenceTransformer(model_name)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        self.index: Optional[faiss.IndexFlatL2] = None
        self.metadata: List[Dict] = []
        self._ensure_parent_dir_with_fallback()
        self._load_index()

    def _ensure_parent_dir_with_fallback(self):
        try:
            self._ensure_parent_dir()
        except ValueError:
            # Fallback path prevents startup failure if configured parent path is a file.
            self.index_path = os.path.join("state", "vector.index")
            self._ensure_parent_dir()

    def _ensure_parent_dir(self):
        parent = os.path.dirname(self.index_path) or "."
        if os.path.exists(parent):
            if not os.path.isdir(parent):
                raise ValueError(
                    f"VECTOR_INDEX_PATH parent exists as a file: {parent}. "
                    f"Delete/rename it or set VECTOR_INDEX_PATH to a different directory."
                )
            return
        try:
            os.makedirs(parent, exist_ok=True)
        except FileExistsError as exc:
            raise ValueError(
                f"Failed to create directory for VECTOR_INDEX_PATH ({parent}); "
                f"it appears to be a file. Remove/rename it or change VECTOR_INDEX_PATH."
            ) from exc

    def _load_index(self):
        if os.path.exists(self.index_path):
            with open(self.index_path, "rb") as fp:
                data = pickle.load(fp)
                self.index = data["index"]
                self.metadata = data["metadata"]
        else:
            self.index = faiss.IndexFlatL2(self.embedding_dim)
            self.metadata = []

    def _save_index(self):
        self._ensure_parent_dir()
        with open(self.index_path, "wb") as fp:
            pickle.dump({"index": self.index, "metadata": self.metadata}, fp)

    def _embed(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.embedding_dim), dtype="float32")
        embeddings = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        return np.array(embeddings, dtype="float32")

    def build(self, chunks: List[Dict]):
        if not chunks:
            return
        self.metadata = chunks
        embeddings = self._embed([chunk["text"] for chunk in chunks])
        self.index = faiss.IndexFlatL2(self.embedding_dim)
        self.index.add(embeddings)
        self._save_index()

    def is_populated(self) -> bool:
        return bool(self.index and self.index.ntotal > 0)

    def search(self, query: str, top_k: int = 4) -> List[Dict]:
        if not self.is_populated():
            return []
        query_emb = self._embed([query])
        distances, positions = self.index.search(query_emb, top_k)
        results = []
        for dist, pos in zip(distances[0], positions[0]):
            if pos == -1:
                continue
            metadata = self.metadata[pos]
            results.append(
                {
                    "source": metadata["source"],
                    "chunk_id": metadata["chunk_id"],
                    "content_type": metadata["content_type"],
                    "text": metadata["text"],
                    "distance": float(dist),
                }
            )
        return results

    def get_chunks(self, limit: int = 40) -> List[Dict]:
        if not self.metadata:
            return []
        return self.metadata[:limit]

    def search_diverse(
        self, query: str, top_k: int = 8, per_source_limit: int = 3, candidate_pool: int = 40
    ) -> List[Dict]:
        """
        Retrieve relevant chunks while preventing one document from dominating results.
        """
        if not self.is_populated():
            return []

        pool_size = max(top_k, candidate_pool)
        pool = self.search(query, top_k=pool_size)
        grouped: dict[str, list[dict]] = defaultdict(list)
        for item in pool:
            grouped[item["source"]].append(item)

        merged: list[dict] = []
        for source_items in grouped.values():
            merged.extend(source_items[:per_source_limit])

        merged.sort(key=lambda item: item["distance"])
        return merged[:top_k]

    def get_chunks_balanced(self, limit: int = 40) -> List[Dict]:
        """
        Return chunks distributed across documents for better multi-document summaries.
        """
        if not self.metadata:
            return []

        by_source: dict[str, list[dict]] = defaultdict(list)
        for item in self.metadata:
            by_source[item["source"]].append(item)

        if not by_source:
            return []

        sources = list(by_source.keys())
        pointer = {source: 0 for source in sources}
        balanced: list[dict] = []

        while len(balanced) < limit:
            progressed = False
            for source in sources:
                index = pointer[source]
                source_items = by_source[source]
                if index < len(source_items):
                    balanced.append(source_items[index])
                    pointer[source] += 1
                    progressed = True
                    if len(balanced) >= limit:
                        break
            if not progressed:
                break

        return balanced
