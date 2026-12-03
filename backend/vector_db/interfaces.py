"""
Abstract Contracts for Pluggable Vector Storage and Embedding Providers.

Follows the Dependency Inversion Principle (DIP) used in backend/parser/
(VCSProvider, EntityExtractor) so VectorKnowledgeBase decouples indexing,
chunking, embedding generation, and vector retrieval from concrete backends.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
import numpy as np


class EmbeddingProvider(ABC):
    """Abstract interface for text/code embedding generators."""

    model_name: str = "abstract"
    dimension: int = 0
    is_native_model: bool = False
    driver_mode: str = "abstract"

    def fit(self, texts: List[str]) -> None:
        """Optional corpus fitting step (used by lexical models like TF-IDF)."""
        return None

    @abstractmethod
    def embed_documents(self, texts: List[str]) -> np.ndarray:
        """
        Encodes a batch of document strings into an L2-normalized float32
        matrix of shape (len(texts), dimension).
        """
        pass

    @abstractmethod
    def embed_query(self, query: str) -> np.ndarray:
        """
        Encodes a single query string into an L2-normalized float32 vector
        of shape (dimension,).
        """
        pass

    def get_info(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "dimension": self.dimension,
            "is_native_model": self.is_native_model,
            "driver_mode": self.driver_mode,
        }


class VectorStore(ABC):
    """Abstract interface for pluggable vector storage and similarity retrieval."""

    backend_name: str = "abstract"
    driver_mode: str = "abstract"

    @abstractmethod
    def index(self, chunks: List[Dict[str, Any]], vectors: Optional[np.ndarray] = None) -> None:
        """Replaces the index with the given chunks and optional precomputed vectors."""
        pass

    @abstractmethod
    def upsert(self, chunks: List[Dict[str, Any]], vectors: Optional[np.ndarray] = None) -> None:
        """Incrementally inserts or updates chunks without rebuilding the whole corpus."""
        pass

    @abstractmethod
    def delete(self, chunk_ids: List[str]) -> int:
        """Deletes chunks matching the specified IDs and returns count removed."""
        pass

    @abstractmethod
    def query(
        self,
        query_vector: Optional[np.ndarray] = None,
        query_text: Optional[str] = None,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Queries top-K similar chunks, optionally constrained by metadata filters
        (e.g., {'file_path': 'src/flask/app.py', 'type': 'function', 'commit_sha': '...'}).
        """
        pass

    @abstractmethod
    def persist(self, directory: str) -> str:
        """Persists index and metadata to disk and returns storage path."""
        pass

    @abstractmethod
    def load(self, directory: str) -> bool:
        """Loads a persisted index from disk. Returns True if loaded successfully."""
        pass

    @abstractmethod
    def count(self) -> int:
        """Returns total number of indexed chunks."""
        pass

    @abstractmethod
    def get_stats(self) -> Dict[str, Any]:
        """Returns diagnostics including backend_name, driver_mode, count, and index_size_bytes."""
        pass

