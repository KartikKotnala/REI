import os
import tempfile
import unittest

import numpy as np

from backend.evaluation.vector_ablation import (
    benchmark_embeddings,
    benchmark_vector_stores,
    run_chunking_retriever_ablation,
)
from backend.vector_db.chunkers import (
    OverlappingWindowChunker,
    SemanticChunker,
    StructureAwareChunker,
    create_chunker,
)
from backend.vector_db.embedders import (
    JinaCodeEmbedder,
    LightweightDenseEmbedder,
    TFIDFEmbedder,
    create_embedder,
)
from backend.vector_db.interfaces import EmbeddingProvider, VectorStore
from backend.vector_db.knowledge_base import VectorKnowledgeBase, build_vector_kb
from backend.vector_db.stores import (
    ChromaVectorStore,
    FAISSVectorStore,
    TFIDFVectorStore,
    create_vector_store,
)


def _sample_parser_data_with_files(repo_root: str):
    app_file = os.path.join(repo_root, "src", "flask", "ctx.py")
    os.makedirs(os.path.dirname(app_file), exist_ok=True)
    with open(app_file, "w", encoding="utf-8") as f:
        f.write(
            "# Module-level glue configuration\n"
            "DEFAULT_TIMEOUT = 30\n\n"
            "class RequestContext:\n"
            "    def push(self):\n"
            "        # pushes request context to _cv_request thread-local\n"
            "        return True\n\n"
            "    def pop(self):\n"
            "        return False\n\n"
            "def unrelated_math_helper(a, b):\n"
            "    return a * b + 42\n"
        )

    bp_file = os.path.join(repo_root, "src", "flask", "blueprints.py")
    with open(bp_file, "w", encoding="utf-8") as f:
        f.write(
            "class Blueprint:\n"
            "    def register(self, app, options):\n"
            "        # attaches deferred routes to Flask app\n"
            "        return app\n"
        )

    return {
        "repo_name": "sample_flask",
        "repo_root": repo_root,
        "git_commit": "abc1234",
        "entities": [
            {
                "id": "src.flask.ctx.RequestContext.push",
                "name": "push",
                "type": "function",
                "file_path": "src/flask/ctx.py",
                "parent_class": "RequestContext",
                "signature": "def push(self):",
                "docstring": "Pushes request context to _cv_request thread-local.",
                "snippet": "return True",
                "start_line": 5,
                "end_line": 7,
            },
            {
                "id": "src.flask.ctx.unrelated_math_helper",
                "name": "unrelated_math_helper",
                "type": "function",
                "file_path": "src/flask/ctx.py",
                "signature": "def unrelated_math_helper(a, b):",
                "docstring": "Multiplies numbers.",
                "snippet": "return a * b + 42",
                "start_line": 12,
                "end_line": 13,
            },
            {
                "id": "src.flask.blueprints.Blueprint.register",
                "name": "register",
                "type": "function",
                "file_path": "src/flask/blueprints.py",
                "parent_class": "Blueprint",
                "signature": "def register(self, app, options):",
                "docstring": "Registers blueprint and attaches deferred routes.",
                "snippet": "return app",
                "start_line": 2,
                "end_line": 4,
            },
        ],
        "imports": [],
    }


class TestInterfacesAndFactories(unittest.TestCase):
    def test_abstract_interfaces_cannot_be_instantiated(self):
        with self.assertRaises(TypeError):
            VectorStore()  # type: ignore[abstract]
        with self.assertRaises(TypeError):
            EmbeddingProvider()  # type: ignore[abstract]

    def test_factories(self):
        self.assertIsInstance(create_vector_store("tfidf"), TFIDFVectorStore)
        self.assertIsInstance(create_vector_store("faiss"), FAISSVectorStore)
        with tempfile.TemporaryDirectory() as tmp:
            chroma_store = create_vector_store("chromadb", persist_dir=tmp)
            self.assertIsInstance(chroma_store, ChromaVectorStore)
            chroma_store.close()
        self.assertIsInstance(create_embedder("tfidf"), TFIDFEmbedder)
        self.assertIsInstance(create_embedder("jina_v2_base_code"), JinaCodeEmbedder)
        self.assertIsInstance(create_embedder("minilm"), LightweightDenseEmbedder)
        self.assertIsInstance(create_chunker("structure_aware"), StructureAwareChunker)
        self.assertIsInstance(create_chunker("overlapping_window"), OverlappingWindowChunker)
        self.assertIsInstance(create_chunker("semantic"), SemanticChunker)


class TestVectorStoresAndPersistence(unittest.TestCase):
    def setUp(self):
        self.embedder = JinaCodeEmbedder(local_files_only=True)
        self.chunks = [
            {
                "chunk_id": "c1",
                "id": "mod.push",
                "name": "push",
                "type": "function",
                "file_path": "src/flask/ctx.py",
                "commit_sha": "sha_1",
                "chunk_strategy": "structure_aware",
                "text": "def push RequestContext _cv_request thread local",
            },
            {
                "chunk_id": "c2",
                "id": "mod.register",
                "name": "register",
                "type": "class",
                "file_path": "src/flask/blueprints.py",
                "commit_sha": "sha_2",
                "chunk_strategy": "structure_aware",
                "text": "class Blueprint register deferred routes",
            },
        ]
        self.vecs = self.embedder.embed_documents([c["text"] for c in self.chunks])

    def test_faiss_index_upsert_persist_and_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = FAISSVectorStore(persist_dir=tmp)
            store.index(self.chunks, self.vecs)
            self.assertEqual(store.count(), 2)

            q = self.embedder.embed_query("RequestContext thread local push")
            hits = store.query(query_vector=q, top_k=5)
            self.assertGreater(len(hits), 0)
            self.assertEqual(hits[0]["id"], "mod.push")

            # Filtered query
            filtered = store.query(query_vector=q, top_k=5, filters={"type": "class"})
            self.assertTrue(all(h["type"] == "class" for h in filtered))

            # Incremental upsert + persist + reload
            extra_chunk = {
                "chunk_id": "c3",
                "id": "mod.jsonify",
                "name": "jsonify",
                "type": "function",
                "file_path": "src/flask/json/__init__.py",
                "commit_sha": "sha_3",
                "text": "def jsonify serialize json response",
            }
            extra_vec = self.embedder.embed_documents([extra_chunk["text"]])
            store.upsert([extra_chunk], extra_vec)
            self.assertEqual(store.count(), 3)

            store.persist(tmp)
            reloaded = FAISSVectorStore()
            self.assertTrue(reloaded.load(tmp))
            self.assertEqual(reloaded.count(), 3)
            self.assertEqual(reloaded.delete(["c3"]), 1)
            self.assertEqual(reloaded.count(), 2)

    def test_chromadb_persistent_collection_and_metadata_filtering(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = ChromaVectorStore(persist_dir=tmp, collection_name="test_col")
            store.index(self.chunks, self.vecs)
            self.assertEqual(store.count(), 2)

            q = self.embedder.embed_query("Blueprint register routes")
            hits_sha = store.query(query_vector=q, top_k=5, filters={"commit_sha": "sha_2"})
            self.assertEqual(len(hits_sha), 1)
            self.assertEqual(hits_sha[0]["id"], "mod.register")

            # Persistence across instance re-open
            store.close()
            reopened = ChromaVectorStore(persist_dir=tmp, collection_name="test_col")
            self.assertEqual(reopened.count(), 2)
            reopened.close()


class TestChunkersAndKnowledgeBase(unittest.TestCase):
    def test_three_chunking_strategies(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdata = _sample_parser_data_with_files(tmp)

            c_struct = StructureAwareChunker().chunk(pdata)
            self.assertEqual(len(c_struct), 3)
            self.assertTrue(all(c["chunk_strategy"] == "structure_aware" for c in c_struct))
            self.assertIn("Class: RequestContext", c_struct[0]["text"])

            c_win = OverlappingWindowChunker(window_tokens=16, overlap_ratio=0.25).chunk(pdata)
            self.assertGreaterEqual(len(c_win), 3)
            self.assertTrue(any("DEFAULT_TIMEOUT" in c["text"] for c in c_win))

            c_sem = SemanticChunker(similarity_threshold=0.2).chunk(pdata)
            self.assertGreaterEqual(len(c_sem), 2)
            self.assertTrue(all(c["chunk_strategy"] == "semantic" for c in c_sem))

    def test_pluggable_kb_and_incremental_upsert(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdata = _sample_parser_data_with_files(tmp)
            kb = build_vector_kb(
                parser_data=pdata,
                backend="chromadb",
                embedder="jina_v2_base_code",
                chunk_strategy="structure_aware",
                persist_dir=os.path.join(tmp, "chroma_db"),
            )
            stats = kb.get_stats()
            self.assertEqual(stats["backend"], "chromadb")
            self.assertEqual(stats["embedding_dimension"], 768)
            self.assertEqual(stats["chunk_count"], 3)

            res = kb.search("RequestContext push thread local", top_k=2)
            self.assertGreater(len(res), 0)
            self.assertEqual(res[0]["file_path"], "src/flask/ctx.py")

            up = kb.upsert_entities(
                [
                    {
                        "id": "src.flask.testing.FlaskClient.session_transaction",
                        "name": "session_transaction",
                        "type": "function",
                        "file_path": "src/flask/testing.py",
                        "signature": "def session_transaction(self):",
                        "snippet": "decrypt cookie session",
                    }
                ],
                commit_sha="sha_inc",
            )
            self.assertEqual(up["upserted"], 1)
            self.assertEqual(kb.get_stats()["chunk_count"], 4)
            kb.close()


class TestVectorAblationSuite(unittest.TestCase):
    def test_storage_embedding_and_3x2_ablation_matrix(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdata = _sample_parser_data_with_files(tmp)
            qa = [
                {
                    "query": "How does RequestContext push to thread-locals?",
                    "ground_truth_files": ["src/flask/ctx.py"],
                },
                {
                    "query": "How are Blueprints registered on Flask app?",
                    "ground_truth_files": ["src/flask/blueprints.py"],
                },
            ]
            commits = [
                {
                    "root_symbol": "src.flask.ctx.RequestContext.push",
                    "diff_snippet": "push _cv_request thread-local",
                    "ground_truth_co_changes": ["src/flask/ctx.py"],
                }
            ]

            storage_res = benchmark_vector_stores(pdata, repo_label="sample_flask")
            self.assertEqual(len(storage_res["storage_benchmarks"]), 3)

            emb_res = benchmark_embeddings(pdata, qa_dataset=qa, commit_scenarios=commits)
            self.assertEqual(len(emb_res["embedding_benchmarks"]), 3)
            self.assertIn("recommendation", emb_res["tradeoff_matrix"])

            abl_res = run_chunking_retriever_ablation(
                pdata,
                dense_backend="faiss",
                qa_dataset=qa,
                commit_scenarios=commits,
            )
            self.assertEqual(len(abl_res["ablation_matrix"]), 6)
            self.assertIn("winning_config", abl_res)


if __name__ == "__main__":
    unittest.main()

