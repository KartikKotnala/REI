"""
Pluggable Vector Knowledge Base for Repository Evolution Intelligence (REI).

Decouples code chunking, embedding generation, and vector storage via Dependency
Inversion (ChunkingStrategy, EmbeddingProvider, VectorStore), supporting:
- Storage backends: Baseline TF-IDF, FAISS (faiss-cpu), ChromaDB (persistent + filtered)
- Embedders: TF-IDF baseline, jinaai/jina-embeddings-v2-base-code, all-MiniLM, Ollama
- Chunkers: Structure-Aware (AST), Overlapping Fixed-Window, Semantic Breakpoint
"""

import time
from typing import Any, Dict, List, Optional

from backend.parser.repo_parser import parse_smartfix_repository
from backend.vector_db.chunkers import ChunkingStrategy, create_chunker
from backend.vector_db.embedders import create_embedder
from backend.vector_db.interfaces import EmbeddingProvider, VectorStore
from backend.vector_db.stores import create_vector_store


class VectorKnowledgeBase:
    """
    Unified semantic vector knowledge base supporting pluggable chunking strategies,
    embedding providers, and vector storage backends.
    """

    def __init__(
        self,
        parser_data: Dict[str, Any],
        backend: str = "tfidf",
        embedder: str = "tfidf",
        chunk_strategy: str = "structure_aware",
        persist_dir: Optional[str] = None,
        commit_sha: Optional[str] = None,
        vector_store: Optional[VectorStore] = None,
        embedding_provider: Optional[EmbeddingProvider] = None,
        chunker: Optional[ChunkingStrategy] = None,
    ):
        self.parser_data = parser_data
        self.backend_name = backend
        self.embedder_name = embedder
        self.chunk_strategy_name = chunk_strategy

        self.entities: List[Dict[str, Any]] = [
            e
            for e in parser_data.get("entities", [])
            if e.get("type") in ["function", "class", "variable", "attribute", "endpoint", "module"]
        ]

        self.embedding_provider: EmbeddingProvider = embedding_provider or create_embedder(embedder)
        self.chunker: ChunkingStrategy = chunker or create_chunker(chunk_strategy)
        self.vector_store: VectorStore = vector_store or create_vector_store(
            backend_name=backend,
            persist_dir=persist_dir,
        )

        # Build chunks & populate vector store
        t0 = time.time()
        self.chunks: List[Dict[str, Any]] = self.chunker.chunk(
            parser_data, commit_sha=commit_sha
        )
        self.documents: List[str] = [c.get("text", "") for c in self.chunks]

        if self.chunks:
            if self.vector_store.backend_name == "tfidf" and self.embedder_name == "tfidf":
                # Fast sparse baseline path inside TFIDFVectorStore
                self.vector_store.index(self.chunks, vectors=None)
            else:
                self.embedding_provider.fit(self.documents)
                vectors = self.embedding_provider.embed_documents(self.documents)
                self.vector_store.index(self.chunks, vectors=vectors)
        else:
            self.vector_store.index([], vectors=None)

        self.index_build_ms: float = round((time.time() - t0) * 1000.0, 2)

    def search(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        if not query or self.vector_store.count() == 0:
            return []

        if self.vector_store.backend_name == "tfidf" and self.embedder_name == "tfidf":
            return self.vector_store.query(
                query_text=query,
                top_k=top_k,
                filters=filters,
            )

        q_vec = self.embedding_provider.embed_query(query)
        return self.vector_store.query(
            query_vector=q_vec,
            query_text=query,
            top_k=top_k,
            filters=filters,
        )

    def upsert_entities(
        self,
        entities: List[Dict[str, Any]],
        commit_sha: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Incrementally updates or inserts entity chunks into the active VectorStore."""
        t0 = time.time()
        sub_parser = {
            "entities": entities,
            "git_commit": commit_sha or self.parser_data.get("git_commit", ""),
            "repo_root": self.parser_data.get("repo_root", ""),
        }
        new_chunks = self.chunker.chunk(sub_parser, commit_sha=commit_sha)
        if not new_chunks:
            return {"upserted": 0, "latency_ms": 0.0}

        if self.vector_store.backend_name == "tfidf" and self.embedder_name == "tfidf":
            self.vector_store.upsert(new_chunks, vectors=None)
        else:
            vecs = self.embedding_provider.embed_documents([c.get("text", "") for c in new_chunks])
            self.vector_store.upsert(new_chunks, vectors=vecs)

        return {
            "upserted": len(new_chunks),
            "latency_ms": round((time.time() - t0) * 1000.0, 2),
        }

    def delete_chunks(self, chunk_ids: List[str]) -> int:
        return self.vector_store.delete(chunk_ids)

    def get_stats(self) -> Dict[str, Any]:
        store_stats = self.vector_store.get_stats()
        emb_info = self.embedding_provider.get_info()
        return {
            "backend": store_stats.get("backend_name", self.backend_name),
            "backend_driver_mode": store_stats.get("driver_mode", ""),
            "embedder": emb_info.get("model_name", self.embedder_name),
            "embedder_driver_mode": emb_info.get("driver_mode", ""),
            "embedder_native_loaded": emb_info.get("is_native_model", False),
            "embedding_dimension": emb_info.get("dimension", 0),
            "chunk_strategy": self.chunker.strategy_name,
            "chunk_count": store_stats.get("count", len(self.chunks)),
            "index_build_ms": self.index_build_ms,
            "index_size_bytes": store_stats.get("index_size_bytes", 0),
        }

    def close(self) -> None:
        if hasattr(self.vector_store, "close"):
            self.vector_store.close()


def build_vector_kb(
    parser_data: Optional[Dict[str, Any]] = None,
    backend: str = "tfidf",
    embedder: str = "tfidf",
    chunk_strategy: str = "structure_aware",
    persist_dir: Optional[str] = None,
) -> VectorKnowledgeBase:
    if parser_data is None:
        parser_data = parse_smartfix_repository()
    return VectorKnowledgeBase(
        parser_data=parser_data,
        backend=backend,
        embedder=embedder,
        chunk_strategy=chunk_strategy,
        persist_dir=persist_dir,
    )


def build_smartfix_vector_kb(parser_data: Optional[Dict[str, Any]] = None) -> VectorKnowledgeBase:
    return build_vector_kb(parser_data=parser_data)


if __name__ == "__main__":
    kb = build_smartfix_vector_kb()
    print("Vector KB stats:", kb.get_stats())
    query = "safety engine rules blocked evaluation"
    results = kb.search(query, top_k=3)
    print(f"Sample query: '{query}' -> Found {len(results)} matches:")
    for r in results:
        print(f"  [{r['similarity_score']}] {r['type'].upper()}: {r['name']} ({r['file_path']})")
