"""
Pluggable Embedding Providers for Code and Software Architecture Retrieval.

Supports:
1. TFIDFEmbedder: Fast sparse-to-dense lexical baseline (zero external model downloads).
2. JinaCodeEmbedder: jinaai/jina-embeddings-v2-base-code (8192-token context window,
   local caching & CPU int8 dynamic quantization, with offline code-subword projection fallback).
3. LightweightDenseEmbedder: all-MiniLM-L6-v2 lightweight dense baseline.
4. OllamaEmbedder: Local Ollama /api/embeddings client (e.g., nomic-embed-code).
"""

import hashlib
import json
import logging
import os
import re
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from backend.vector_db.interfaces import EmbeddingProvider

logger = logging.getLogger(__name__)


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """L2-normalizes a 1D or 2D numpy array safely as float32."""
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return (arr / norm) if norm > 1e-12 else arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return (arr / norms).astype(np.float32)


def _tokenize_code(text: str) -> List[str]:
    """
    Code-aware tokenizer splitting snake_case, CamelCase, dot-qualified symbols,
    and path segments so semantic code similarity works cleanly even offline.
    """
    if not text:
        return []
    # Split CamelCase -> Camel Case
    expanded = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    raw_tokens = re.findall(r"[A-Za-z0-9_]+", expanded)
    tokens: List[str] = []
    for tok in raw_tokens:
        low = tok.lower()
        tokens.append(low)
        if "_" in low:
            for part in low.split("_"):
                if len(part) >= 2:
                    tokens.append(part)
    # Add adjacent code token bigrams for structural phrase sensitivity
    bigrams = [f"{tokens[i]}::{tokens[i + 1]}" for i in range(len(tokens) - 1)]
    return tokens + bigrams


def _project_code_subwords(texts: List[str], dimension: int = 768) -> np.ndarray:
    """
    Deterministic signed feature-hashing projection into a fixed `dimension`
    dense space for offline fallback when transformer weights are unavailable.
    """
    mat = np.zeros((len(texts), dimension), dtype=np.float32)
    for row_idx, text in enumerate(texts):
        tokens = _tokenize_code(text)
        if not tokens:
            continue
        for pos, tok in enumerate(tokens):
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(digest, "little")
            col = val % dimension
            sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
            # Weight identifiers/bigrams slightly higher when they appear in header/signature
            weight = 1.25 if pos < 20 else 1.0
            mat[row_idx, col] += sign * weight
    return _l2_normalize(mat)


class TFIDFEmbedder(EmbeddingProvider):
    """Baseline lexical TF-IDF embedder wrapping scikit-learn TfidfVectorizer."""

    def __init__(self, max_features: int = 4096):
        self.model_name = "tfidf-baseline"
        self.max_features = max_features
        self.vectorizer = TfidfVectorizer(
            token_pattern=r"(?u)\b\w+\b",
            stop_words=None,
            max_features=max_features,
        )
        self.dimension = 0
        self.is_native_model = True
        self.driver_mode = "sklearn_tfidf"
        self._fitted = False

    def fit(self, texts: List[str]) -> None:
        if not texts:
            self._fitted = False
            self.dimension = 0
            return
        self.vectorizer.fit(texts)
        self._fitted = True
        self.dimension = len(self.vectorizer.vocabulary_)

    def embed_documents(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, max(1, self.dimension)), dtype=np.float32)
        if not self._fitted:
            self.fit(texts)
        sparse_mat = self.vectorizer.transform(texts)
        return _l2_normalize(sparse_mat.toarray())

    def embed_query(self, query: str) -> np.ndarray:
        if not self._fitted or not query:
            return np.zeros((max(1, self.dimension),), dtype=np.float32)
        vec = self.vectorizer.transform([query]).toarray()[0]
        return _l2_normalize(vec)


class JinaCodeEmbedder(EmbeddingProvider):
    """
    Code embedding provider targeting `jinaai/jina-embeddings-v2-base-code`
    (8192-token context window, 768 dimensions).

    Supports:
    - Local model caching in ~/.cache/rei/embeddings
    - CPU-friendly dynamic int8 quantization via PyTorch
    - SentenceTransformer / HuggingFace Transformers loading
    - Deterministic offline code-subword projection fallback when weights/libs are absent
    """

    MODEL_ID = "jinaai/jina-embeddings-v2-base-code"

    def __init__(
        self,
        model_id: str = MODEL_ID,
        max_seq_length: int = 8192,
        cache_dir: Optional[str] = None,
        quantize_cpu: bool = True,
        local_files_only: bool = False,
        batch_size: int = 16,
    ):
        self.model_name = model_id
        self.max_seq_length = max_seq_length
        self.dimension = 768
        self.cache_dir = str(
            Path(cache_dir) if cache_dir else Path.home() / ".cache" / "rei" / "embeddings"
        )
        self.quantize_cpu = quantize_cpu
        self.local_files_only = local_files_only
        self.batch_size = batch_size
        self.is_native_model = False
        self.driver_mode = "uninitialized"
        self._st_model = None
        self._hf_model = None
        self._hf_tokenizer = None
        self._initialized = False

    def _ensure_loaded(self) -> None:
        if self._initialized:
            return
        self._initialized = True
        os.makedirs(self.cache_dir, exist_ok=True)

        # Attempt 1: sentence-transformers
        try:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(
                self.model_name,
                trust_remote_code=True,
                cache_folder=self.cache_dir,
                local_files_only=self.local_files_only,
            )
            model.max_seq_length = self.max_seq_length
            if self.quantize_cpu:
                try:
                    import torch

                    if not torch.cuda.is_available():
                        model = torch.quantization.quantize_dynamic(
                            model, {torch.nn.Linear}, dtype=torch.qint8
                        )
                except Exception:
                    pass
            self._st_model = model
            self.is_native_model = True
            self.driver_mode = (
                "sentence_transformers_int8_cpu" if self.quantize_cpu else "sentence_transformers"
            )
            return
        except Exception as e:
            logger.debug(f"SentenceTransformer load skipped for {self.model_name}: {e}")

        # Attempt 2: Hugging Face transformers AutoModel
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                trust_remote_code=True,
                cache_dir=self.cache_dir,
                local_files_only=self.local_files_only,
            )
            model = AutoModel.from_pretrained(
                self.model_name,
                trust_remote_code=True,
                cache_dir=self.cache_dir,
                local_files_only=self.local_files_only,
            )
            model.eval()
            if self.quantize_cpu and not torch.cuda.is_available():
                model = torch.quantization.quantize_dynamic(
                    model, {torch.nn.Linear}, dtype=torch.qint8
                )
            self._hf_tokenizer = tokenizer
            self._hf_model = model
            self.is_native_model = True
            self.driver_mode = (
                "hf_transformers_int8_cpu" if self.quantize_cpu else "hf_transformers"
            )
            return
        except Exception as e:
            logger.debug(f"Transformers load skipped for {self.model_name}: {e}")

        # Fallback: deterministic code-aware 768-dim subword projection
        self.is_native_model = False
        self.driver_mode = "code_subword_projection_fallback"

    def embed_documents(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        self._ensure_loaded()

        if self._st_model is not None:
            vecs = self._st_model.encode(
                texts,
                batch_size=self.batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            return np.asarray(vecs, dtype=np.float32)

        if self._hf_model is not None and self._hf_tokenizer is not None:
            import torch

            all_vecs: List[np.ndarray] = []
            with torch.no_grad():
                for i in range(0, len(texts), self.batch_size):
                    batch = texts[i : i + self.batch_size]
                    enc = self._hf_tokenizer(
                        batch,
                        padding=True,
                        truncation=True,
                        max_length=self.max_seq_length,
                        return_tensors="pt",
                    )
                    out = self._hf_model(**enc)
                    mask = enc["attention_mask"].unsqueeze(-1).expand(out.last_hidden_state.size()).float()
                    summed = (out.last_hidden_state * mask).sum(dim=1)
                    counts = mask.sum(dim=1).clamp(min=1e-9)
                    pooled = (summed / counts).cpu().numpy()
                    all_vecs.append(_l2_normalize(pooled))
            return np.vstack(all_vecs) if all_vecs else np.zeros((0, self.dimension), dtype=np.float32)

        return _project_code_subwords(texts, dimension=self.dimension)

    def embed_query(self, query: str) -> np.ndarray:
        if not query:
            return np.zeros((self.dimension,), dtype=np.float32)
        return self.embed_documents([query])[0]


class LightweightDenseEmbedder(JinaCodeEmbedder):
    """Lightweight fast dense baseline targeting `sentence-transformers/all-MiniLM-L6-v2`."""

    def __init__(self, cache_dir: Optional[str] = None, local_files_only: bool = False):
        super().__init__(
            model_id="sentence-transformers/all-MiniLM-L6-v2",
            max_seq_length=512,
            cache_dir=cache_dir,
            quantize_cpu=False,
            local_files_only=local_files_only,
            batch_size=32,
        )
        self.dimension = 384


class OllamaEmbedder(EmbeddingProvider):
    """Local Ollama /api/embeddings client (e.g., nomic-embed-code) with fallback."""

    def __init__(
        self,
        model_name: str = "nomic-embed-code",
        base_url: str = "http://localhost:11434",
        dimension: int = 768,
    ):
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.dimension = dimension
        self.is_native_model = False
        self.driver_mode = "ollama_embeddings"

    def _embed_one(self, text: str) -> Optional[np.ndarray]:
        payload = json.dumps({"model": self.model_name, "prompt": text[:8000]}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/embeddings",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=4.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                emb = data.get("embedding")
                if emb:
                    self.is_native_model = True
                    self.dimension = len(emb)
                    return _l2_normalize(np.asarray(emb, dtype=np.float32))
        except Exception:
            return None
        return None

    def embed_documents(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        first = self._embed_one(texts[0])
        if first is None:
            self.is_native_model = False
            self.driver_mode = "code_subword_projection_fallback"
            return _project_code_subwords(texts, dimension=self.dimension)
        rows = [first]
        for t in texts[1:]:
            vec = self._embed_one(t)
            rows.append(vec if vec is not None else _project_code_subwords([t], dimension=self.dimension)[0])
        return np.vstack(rows)

    def embed_query(self, query: str) -> np.ndarray:
        if not query:
            return np.zeros((self.dimension,), dtype=np.float32)
        vec = self._embed_one(query)
        if vec is not None:
            return vec
        self.driver_mode = "code_subword_projection_fallback"
        return _project_code_subwords([query], dimension=self.dimension)[0]


def create_embedder(provider_name: str = "tfidf", **kwargs: Any) -> EmbeddingProvider:
    """Factory creating an EmbeddingProvider from a normalized identifier."""
    key = (provider_name or "tfidf").strip().lower()
    if key in ("tfidf", "tfidf-baseline", "sparse"):
        return TFIDFEmbedder(**kwargs)
    if key in ("jina", "jina_v2_base_code", "jinaai/jina-embeddings-v2-base-code", "jina-code"):
        return JinaCodeEmbedder(**kwargs)
    if key in ("minilm", "all-minilm", "all-minilm-l6-v2"):
        return LightweightDenseEmbedder(**kwargs)
    if key in ("ollama", "nomic-embed-code"):
        return OllamaEmbedder(**kwargs)
    raise ValueError(f"Unknown embedding provider: '{provider_name}'")

