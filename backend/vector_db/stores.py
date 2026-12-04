"""
Pluggable Vector Storage Backends:
1. TFIDFVectorStore: Baseline sparse TF-IDF cosine-similarity retriever.
2. FAISSVectorStore: In-memory/disk-persisted FAISS IndexFlatIP (with NumPy IP fallback).
3. ChromaVectorStore: Persistent metadata-filtered ChromaDB collection (with SQLite fallback).
"""

import json
import logging
import os
import pickle
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from backend.vector_db.interfaces import VectorStore

logger = logging.getLogger(__name__)


def _matches_filters(meta: Dict[str, Any], filters: Optional[Dict[str, Any]]) -> bool:
    if not filters:
        return True
    for key, expected in filters.items():
        if expected is None or expected == "":
            continue
        actual = meta.get(key)
        if isinstance(expected, (list, tuple, set)):
            if actual not in expected:
                return False
        elif key == "file_path" and isinstance(expected, str) and isinstance(actual, str):
            if expected not in actual and actual != expected:
                return False
        elif actual != expected:
            return False
    return True


def _format_hit(chunk: Dict[str, Any], score: float) -> Dict[str, Any]:
    snippet = chunk.get("snippet", "") or chunk.get("text", "")
    if len(snippet) > 200 and not snippet.endswith("..."):
        snippet = snippet[:200] + "..."
    return {
        "id": chunk.get("id", chunk.get("chunk_id", "")),
        "chunk_id": chunk.get("chunk_id", chunk.get("id", "")),
        "name": chunk.get("name", ""),
        "type": chunk.get("type", "function"),
        "file_path": chunk.get("file_path", ""),
        "signature": chunk.get("signature", ""),
        "snippet": snippet,
        "commit_sha": chunk.get("commit_sha", ""),
        "chunk_strategy": chunk.get("chunk_strategy", "structure_aware"),
        "similarity_score": round(float(score), 4),
    }


def _directory_size_bytes(directory: Optional[str]) -> int:
    if not directory or not os.path.exists(directory):
        return 0
    total = 0
    for root, _, files in os.walk(directory):
        for fn in files:
            try:
                total += os.path.getsize(os.path.join(root, fn))
            except OSError:
                pass
    return total


class TFIDFVectorStore(VectorStore):
    """Baseline sparse TF-IDF backend wrapped under the VectorStore interface."""

    def __init__(self):
        self.backend_name = "tfidf"
        self.driver_mode = "sklearn_tfidf_sparse"
        self._chunks: List[Dict[str, Any]] = []
        self._id_to_idx: Dict[str, int] = {}
        self._vectorizer = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", stop_words=None)
        self._matrix = None

    def _refit(self) -> None:
        docs = [c.get("text", "") for c in self._chunks]
        if docs:
            self._matrix = self._vectorizer.fit_transform(docs)
        else:
            self._matrix = None

    def index(self, chunks: List[Dict[str, Any]], vectors: Optional[np.ndarray] = None) -> None:
        self._chunks = [dict(c) for c in chunks]
        self._id_to_idx = {
            c.get("chunk_id", c.get("id", str(i))): i for i, c in enumerate(self._chunks)
        }
        self._refit()

    def upsert(self, chunks: List[Dict[str, Any]], vectors: Optional[np.ndarray] = None) -> None:
        for chunk in chunks:
            cid = chunk.get("chunk_id", chunk.get("id", ""))
            if cid in self._id_to_idx:
                self._chunks[self._id_to_idx[cid]] = dict(chunk)
            else:
                self._id_to_idx[cid] = len(self._chunks)
                self._chunks.append(dict(chunk))
        self._refit()

    def delete(self, chunk_ids: List[str]) -> int:
        to_remove = set(chunk_ids)
        before = len(self._chunks)
        self._chunks = [
            c for c in self._chunks if c.get("chunk_id", c.get("id", "")) not in to_remove
        ]
        removed = before - len(self._chunks)
        if removed > 0:
            self._id_to_idx = {
                c.get("chunk_id", c.get("id", str(i))): i for i, c in enumerate(self._chunks)
            }
            self._refit()
        return removed

    def query(
        self,
        query_vector: Optional[np.ndarray] = None,
        query_text: Optional[str] = None,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        if self._matrix is None or not query_text:
            return []
        q_vec = self._vectorizer.transform([query_text])
        scores = cosine_similarity(q_vec, self._matrix).flatten()
        ranked_indices = np.argsort(scores)[::-1]

        results: List[Dict[str, Any]] = []
        for idx in ranked_indices:
            score = float(scores[idx])
            if score <= 0.01:
                break
            chunk = self._chunks[int(idx)]
            if not _matches_filters(chunk, filters):
                continue
            results.append(_format_hit(chunk, score))
            if len(results) >= top_k:
                break
        return results

    def persist(self, directory: str) -> str:
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, "tfidf_store.pkl")
        with open(path, "wb") as f:
            pickle.dump(
                {"chunks": self._chunks, "vectorizer": self._vectorizer, "matrix": self._matrix},
                f,
            )
        return path

    def load(self, directory: str) -> bool:
        path = os.path.join(directory, "tfidf_store.pkl")
        if not os.path.exists(path):
            return False
        with open(path, "rb") as f:
            payload = pickle.load(f)
        self._chunks = payload.get("chunks", [])
        self._vectorizer = payload.get("vectorizer", self._vectorizer)
        self._matrix = payload.get("matrix")
        self._id_to_idx = {
            c.get("chunk_id", c.get("id", str(i))): i for i, c in enumerate(self._chunks)
        }
        return True

    def count(self) -> int:
        return len(self._chunks)

    def get_stats(self) -> Dict[str, Any]:
        mat_bytes = 0
        if self._matrix is not None:
            mat_bytes = (
                self._matrix.data.nbytes
                + self._matrix.indices.nbytes
                + self._matrix.indptr.nbytes
            )
        return {
            "backend_name": self.backend_name,
            "driver_mode": self.driver_mode,
            "count": self.count(),
            "index_size_bytes": int(mat_bytes),
        }


class FAISSVectorStore(VectorStore):
    """
    Fast cosine-similarity / inner-product dense vector index backed by `faiss-cpu`
    (`faiss.IndexFlatIP` on L2-normalized vectors), with disk persistence and
    clean NumPy inner-product fallback when `faiss` is not installed.
    """

    def __init__(self, persist_dir: Optional[str] = None):
        self.backend_name = "faiss"
        self.persist_dir = persist_dir
        self._chunks: List[Dict[str, Any]] = []
        self._id_to_idx: Dict[str, int] = {}
        self._vectors: Optional[np.ndarray] = None
        self._faiss_index = None
        self._faiss = None
        try:
            import faiss  # type: ignore

            self._faiss = faiss
            self.driver_mode = "native_faiss_index_flat_ip"
        except ImportError:
            self.driver_mode = "numpy_ip_fallback"

    def _rebuild_index(self) -> None:
        if self._vectors is None or len(self._vectors) == 0:
            self._faiss_index = None
            return
        vecs = np.ascontiguousarray(self._vectors, dtype=np.float32)
        if self._faiss is not None:
            dim = vecs.shape[1]
            idx = self._faiss.IndexFlatIP(dim)
            idx.add(vecs)
            self._faiss_index = idx
        self._vectors = vecs

    def index(self, chunks: List[Dict[str, Any]], vectors: Optional[np.ndarray] = None) -> None:
        self._chunks = [dict(c) for c in chunks]
        self._id_to_idx = {
            c.get("chunk_id", c.get("id", str(i))): i for i, c in enumerate(self._chunks)
        }
        if vectors is not None and len(vectors) > 0:
            self._vectors = np.asarray(vectors, dtype=np.float32)
        else:
            self._vectors = None
        self._rebuild_index()

    def upsert(self, chunks: List[Dict[str, Any]], vectors: Optional[np.ndarray] = None) -> None:
        if vectors is None or len(chunks) == 0:
            return
        vecs = np.asarray(vectors, dtype=np.float32)
        new_vecs: List[np.ndarray] = []
        need_rebuild = False

        for i, chunk in enumerate(chunks):
            cid = chunk.get("chunk_id", chunk.get("id", ""))
            v = vecs[i]
            if cid in self._id_to_idx and self._vectors is not None:
                pos = self._id_to_idx[cid]
                self._chunks[pos] = dict(chunk)
                self._vectors[pos] = v
                need_rebuild = True
            else:
                self._id_to_idx[cid] = len(self._chunks)
                self._chunks.append(dict(chunk))
                new_vecs.append(v)

        if new_vecs:
            add_mat = np.vstack(new_vecs).astype(np.float32)
            if self._vectors is None or len(self._vectors) == 0:
                self._vectors = add_mat
                self._rebuild_index()
            else:
                self._vectors = np.vstack([self._vectors, add_mat]).astype(np.float32)
                if self._faiss_index is not None and not need_rebuild:
                    self._faiss_index.add(np.ascontiguousarray(add_mat, dtype=np.float32))
                else:
                    self._rebuild_index()
        elif need_rebuild:
            self._rebuild_index()

    def delete(self, chunk_ids: List[str]) -> int:
        to_remove = set(chunk_ids)
        keep_indices = [
            i for i, c in enumerate(self._chunks)
            if c.get("chunk_id", c.get("id", "")) not in to_remove
        ]
        removed = len(self._chunks) - len(keep_indices)
        if removed <= 0:
            return 0
        self._chunks = [self._chunks[i] for i in keep_indices]
        self._id_to_idx = {
            c.get("chunk_id", c.get("id", str(i))): i for i, c in enumerate(self._chunks)
        }
        if self._vectors is not None and keep_indices:
            self._vectors = self._vectors[keep_indices]
        else:
            self._vectors = None
        self._rebuild_index()
        return removed

    def query(
        self,
        query_vector: Optional[np.ndarray] = None,
        query_text: Optional[str] = None,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        if query_vector is None or self._vectors is None or len(self._chunks) == 0:
            return []

        q = np.asarray(query_vector, dtype=np.float32).reshape(1, -1)
        search_k = min(len(self._chunks), top_k * 5 if filters else top_k)

        if self._faiss_index is not None:
            scores_arr, idx_arr = self._faiss_index.search(np.ascontiguousarray(q), search_k)
            scores = scores_arr[0]
            indices = idx_arr[0]
        else:
            sims = (self._vectors @ q[0]).astype(np.float32)
            indices = np.argsort(sims)[::-1][:search_k]
            scores = sims[indices]

        results: List[Dict[str, Any]] = []
        for idx, score in zip(indices, scores):
            if int(idx) < 0 or float(score) <= 0.01:
                continue
            chunk = self._chunks[int(idx)]
            if not _matches_filters(chunk, filters):
                continue
            results.append(_format_hit(chunk, float(score)))
            if len(results) >= top_k:
                break
        return results

    def persist(self, directory: str) -> str:
        os.makedirs(directory, exist_ok=True)
        meta_path = os.path.join(directory, "faiss_metadata.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(self._chunks, f)
        if self._faiss is not None and self._faiss_index is not None:
            self._faiss.write_index(self._faiss_index, os.path.join(directory, "faiss.index"))
        elif self._vectors is not None:
            np.save(os.path.join(directory, "faiss_vectors.npy"), self._vectors)
        return directory

    def load(self, directory: str) -> bool:
        meta_path = os.path.join(directory, "faiss_metadata.json")
        if not os.path.exists(meta_path):
            return False
        with open(meta_path, "r", encoding="utf-8") as f:
            self._chunks = json.load(f)
        self._id_to_idx = {
            c.get("chunk_id", c.get("id", str(i))): i for i, c in enumerate(self._chunks)
        }
        idx_path = os.path.join(directory, "faiss.index")
        npy_path = os.path.join(directory, "faiss_vectors.npy")
        if self._faiss is not None and os.path.exists(idx_path):
            self._faiss_index = self._faiss.read_index(idx_path)
            return True
        if os.path.exists(npy_path):
            self._vectors = np.load(npy_path)
            self._rebuild_index()
            return True
        return False

    def count(self) -> int:
        return len(self._chunks)

    def get_stats(self) -> Dict[str, Any]:
        vec_bytes = int(self._vectors.nbytes) if self._vectors is not None else 0
        return {
            "backend_name": self.backend_name,
            "driver_mode": self.driver_mode,
            "count": self.count(),
            "index_size_bytes": vec_bytes,
        }


class ChromaVectorStore(VectorStore):
    """
    Persistent metadata-filtered vector collection targeting `chromadb`,
    with a SQLite3 persistent metadata+vector fallback when `chromadb` is not installed.
    """

    def __init__(
        self,
        persist_dir: Optional[str] = None,
        collection_name: str = "rei_code_chunks",
    ):
        self.backend_name = "chromadb"
        self.persist_dir = persist_dir or str(Path.home() / ".cache" / "rei" / "chroma")
        self.collection_name = collection_name
        self._chroma_client = None
        self._collection = None
        self._conn: Optional[sqlite3.Connection] = None

        try:
            import chromadb  # type: ignore

            os.makedirs(self.persist_dir, exist_ok=True)
            self._chroma_client = chromadb.PersistentClient(path=self.persist_dir)
            self._collection = self._chroma_client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            self.driver_mode = "native_chromadb"
        except Exception:
            os.makedirs(self.persist_dir, exist_ok=True)
            self._db_path = os.path.join(self.persist_dir, f"{self.collection_name}.sqlite3")
            self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
            self._init_sqlite_schema()
            self.driver_mode = "sqlite_persistent_fallback"

    def _init_sqlite_schema(self) -> None:
        if self._conn is None:
            return
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id TEXT PRIMARY KEY,
                entity_id TEXT,
                name TEXT,
                entity_type TEXT,
                file_path TEXT,
                signature TEXT,
                snippet TEXT,
                commit_sha TEXT,
                chunk_strategy TEXT,
                text TEXT,
                vector BLOB
            )
            """
        )
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_file ON chunks(file_path)")
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_type ON chunks(entity_type)")
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_commit ON chunks(commit_sha)")
        self._conn.commit()

    def index(self, chunks: List[Dict[str, Any]], vectors: Optional[np.ndarray] = None) -> None:
        if self._collection is not None and self._chroma_client is not None:
            try:
                self._chroma_client.delete_collection(self.collection_name)
            except Exception:
                pass
            self._collection = self._chroma_client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            self.upsert(chunks, vectors)
            return

        if self._conn is not None:
            self._conn.execute("DELETE FROM chunks")
            self._conn.commit()
            self.upsert(chunks, vectors)

    def upsert(self, chunks: List[Dict[str, Any]], vectors: Optional[np.ndarray] = None) -> None:
        if not chunks or vectors is None:
            return
        vecs = np.asarray(vectors, dtype=np.float32)

        if self._collection is not None:
            ids = [c.get("chunk_id", c.get("id", str(i))) for i, c in enumerate(chunks)]
            docs = [c.get("text", "") for c in chunks]
            metas = [
                {
                    "id": str(c.get("id", "")),
                    "name": str(c.get("name", "")),
                    "type": str(c.get("type", "function")),
                    "file_path": str(c.get("file_path", "")),
                    "signature": str(c.get("signature", ""))[:250],
                    "snippet": str(c.get("snippet", ""))[:300],
                    "commit_sha": str(c.get("commit_sha", "")),
                    "chunk_strategy": str(c.get("chunk_strategy", "structure_aware")),
                }
                for c in chunks
            ]
            self._collection.upsert(
                ids=ids,
                embeddings=vecs.tolist(),
                documents=docs,
                metadatas=metas,
            )
            return

        if self._conn is not None:
            rows = []
            for i, c in enumerate(chunks):
                cid = c.get("chunk_id", c.get("id", str(i)))
                rows.append(
                    (
                        cid,
                        c.get("id", cid),
                        c.get("name", ""),
                        c.get("type", "function"),
                        c.get("file_path", ""),
                        c.get("signature", ""),
                        c.get("snippet", c.get("text", ""))[:240],
                        c.get("commit_sha", ""),
                        c.get("chunk_strategy", "structure_aware"),
                        c.get("text", ""),
                        vecs[i].astype(np.float32).tobytes(),
                    )
                )
            self._conn.executemany(
                """
                INSERT OR REPLACE INTO chunks
                (chunk_id, entity_id, name, entity_type, file_path, signature, snippet, commit_sha, chunk_strategy, text, vector)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            self._conn.commit()

    def delete(self, chunk_ids: List[str]) -> int:
        if not chunk_ids:
            return 0
        if self._collection is not None:
            before = self.count()
            self._collection.delete(ids=chunk_ids)
            return max(0, before - self.count())

        if self._conn is not None:
            placeholders = ",".join("?" for _ in chunk_ids)
            cur = self._conn.execute(
                f"DELETE FROM chunks WHERE chunk_id IN ({placeholders})", chunk_ids
            )
            self._conn.commit()
            return cur.rowcount or 0
        return 0

    def query(
        self,
        query_vector: Optional[np.ndarray] = None,
        query_text: Optional[str] = None,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        if query_vector is None:
            return []
        q = np.asarray(query_vector, dtype=np.float32).flatten()

        if self._collection is not None:
            where = None
            if filters:
                cleaned = {k: v for k, v in filters.items() if v is not None and v != ""}
                if len(cleaned) == 1:
                    where = cleaned
                elif len(cleaned) > 1:
                    where = {"$and": [{k: v} for k, v in cleaned.items()]}
            res = self._collection.query(
                query_embeddings=[q.tolist()],
                n_results=top_k,
                where=where,
            )
            ids = (res.get("ids") or [[]])[0]
            metas = (res.get("metadatas") or [[]])[0]
            dists = (res.get("distances") or [[]])[0]
            hits: List[Dict[str, Any]] = []
            for cid, meta, dist in zip(ids, metas, dists):
                sim = max(0.0, 1.0 - float(dist))
                if sim <= 0.01:
                    continue
                chunk = dict(meta or {})
                chunk["chunk_id"] = cid
                hits.append(_format_hit(chunk, sim))
            return hits

        if self._conn is not None:
            clauses: List[str] = []
            params: List[Any] = []
            if filters:
                if filters.get("file_path"):
                    clauses.append("file_path LIKE ?")
                    params.append(f"%{filters['file_path']}%")
                if filters.get("type"):
                    clauses.append("entity_type = ?")
                    params.append(filters["type"])
                if filters.get("commit_sha"):
                    clauses.append("commit_sha = ?")
                    params.append(filters["commit_sha"])
                if filters.get("chunk_strategy"):
                    clauses.append("chunk_strategy = ?")
                    params.append(filters["chunk_strategy"])

            sql = "SELECT chunk_id, entity_id, name, entity_type, file_path, signature, snippet, commit_sha, chunk_strategy, text, vector FROM chunks"
            if clauses:
                sql += " WHERE " + " AND ".join(clauses)
            rows = self._conn.execute(sql, params).fetchall()
            if not rows:
                return []

            vecs = np.vstack([np.frombuffer(r[10], dtype=np.float32) for r in rows])
            sims = vecs @ q
            top_idx = np.argsort(sims)[::-1][:top_k]
            hits = []
            for idx in top_idx:
                sim = float(sims[int(idx)])
                if sim <= 0.01:
                    continue
                r = rows[int(idx)]
                chunk = {
                    "chunk_id": r[0],
                    "id": r[1],
                    "name": r[2],
                    "type": r[3],
                    "file_path": r[4],
                    "signature": r[5],
                    "snippet": r[6],
                    "commit_sha": r[7],
                    "chunk_strategy": r[8],
                    "text": r[9],
                }
                hits.append(_format_hit(chunk, sim))
            return hits

        return []

    def persist(self, directory: str) -> str:
        # Both PersistentClient and SQLite persist eagerly in self.persist_dir
        return self.persist_dir

    def load(self, directory: str) -> bool:
        self.persist_dir = directory
        return os.path.exists(directory)

    def count(self) -> int:
        if self._collection is not None:
            return int(self._collection.count())
        if self._conn is not None:
            row = self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()
            return int(row[0]) if row else 0
        return 0

    def get_stats(self) -> Dict[str, Any]:
        return {
            "backend_name": self.backend_name,
            "driver_mode": self.driver_mode,
            "count": self.count(),
            "persist_dir": self.persist_dir,
            "index_size_bytes": _directory_size_bytes(self.persist_dir),
        }

    def close(self) -> None:
        """Closes underlying SQLite/Chroma connections so temporary dirs can be removed on Windows."""
        if getattr(self, "_conn", None) is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def __del__(self):
        self.close()


def create_vector_store(
    backend_name: str = "tfidf",
    persist_dir: Optional[str] = None,
    collection_name: str = "rei_code_chunks",
) -> VectorStore:
    """Factory creating a VectorStore backend ('tfidf', 'faiss', or 'chromadb')."""
    key = (backend_name or "tfidf").strip().lower()
    if key in ("tfidf", "baseline", "sklearn"):
        return TFIDFVectorStore()
    if key in ("faiss", "faiss-cpu"):
        return FAISSVectorStore(persist_dir=persist_dir)
    if key in ("chromadb", "chroma"):
        return ChromaVectorStore(persist_dir=persist_dir, collection_name=collection_name)
    raise ValueError(f"Unknown vector store backend: '{backend_name}'")

