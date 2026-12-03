import React, { useEffect, useState } from 'react';
import { apiUrl } from '../api';
import { Database, Search, Sparkles, Sliders, Filter } from 'lucide-react';

export default function VectorKBView() {
  const [query, setQuery] = useState('request context thread local proxy');
  const [topK, setTopK] = useState(5);
  const [backend, setBackend] = useState('tfidf');
  const [embedder, setEmbedder] = useState('tfidf');
  const [chunkStrategy, setChunkStrategy] = useState('structure_aware');
  const [filterFilePath, setFilterFilePath] = useState('');
  const [filterType, setFilterType] = useState('');
  const [kbStats, setKbStats] = useState(null);
  const [results, setResults] = useState(null);
  const [loading, setLoading] = useState(false);
  const [configuring, setConfiguring] = useState(false);

  useEffect(() => {
    fetch(apiUrl('/api/vector-db/config'))
      .then(res => res.json())
      .then(d => {
        if (d?.active) {
          setKbStats(d.active);
          if (d.active.backend) setBackend(d.active.backend);
          if (d.active.chunk_strategy) setChunkStrategy(d.active.chunk_strategy);
        }
      })
      .catch(err => console.error(err));
  }, []);

  const handleApplyConfig = () => {
    setConfiguring(true);
    fetch(apiUrl('/api/vector-db/configure'), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ backend, embedder, chunk_strategy: chunkStrategy }),
    })
      .then(res => res.json())
      .then(d => {
        if (d?.stats) setKbStats(d.stats);
        setConfiguring(false);
      })
      .catch(err => {
        console.error(err);
        setConfiguring(false);
      });
  };

  const handleSearch = (e) => {
    if (e) e.preventDefault();
    setLoading(true);
    const filters = {};
    if (filterFilePath.trim()) filters.file_path = filterFilePath.trim();
    if (filterType.trim()) filters.type = filterType.trim();

    fetch(apiUrl('/api/vector-db/search'), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        query,
        top_k: topK,
        filters: Object.keys(filters).length > 0 ? filters : null,
      }),
    })
      .then(res => res.json())
      .then(d => {
        setResults(d);
        if (d?.kb_stats) setKbStats(d.kb_stats);
        setLoading(false);
      })
      .catch(err => {
        console.error(err);
        setLoading(false);
      });
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-2">
        <div>
          <h2 className="text-2xl font-bold text-white flex items-center gap-2">
            <Database className="text-indigo-400" /> Pluggable Vector Knowledge Base
          </h2>
          <p className="text-slate-400 text-sm mt-1">
            Configure vector storage (TF-IDF, FAISS, ChromaDB), embedding model, and chunking strategy with metadata-filtered retrieval.
          </p>
        </div>
        {kbStats && (
          <div className="text-xs font-mono bg-slate-900 border border-slate-800 px-3 py-2 rounded-lg text-slate-300">
            Active: <span className="text-indigo-400 font-bold">{kbStats.backend}</span> ({kbStats.backend_driver_mode}) &bull;{' '}
            <span className="text-emerald-400">{kbStats.chunk_count}</span> chunks ({kbStats.chunk_strategy}) &bull; {kbStats.index_build_ms} ms
          </div>
        )}
      </div>

      {/* Pluggable Storage / Embedder / Chunker Config */}
      <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 space-y-4">
        <div className="flex items-center justify-between">
          <h3 className="text-xs font-bold text-slate-300 uppercase tracking-wider flex items-center gap-2 font-mono">
            <Sliders className="w-4 h-4 text-indigo-400" /> Retriever &amp; Chunking Configuration
          </h3>
          <button
            type="button"
            onClick={handleApplyConfig}
            disabled={configuring}
            className="px-4 py-1.5 bg-emerald-600 hover:bg-emerald-500 text-white font-semibold text-xs rounded-lg transition disabled:opacity-50"
          >
            {configuring ? 'Re-indexing...' : 'Apply & Re-index'}
          </button>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs font-mono">
          <div>
            <label className="block text-slate-400 uppercase mb-1.5">Vector Store Backend</label>
            <select
              value={backend}
              onChange={(e) => setBackend(e.target.value)}
              className="w-full bg-slate-950 border border-slate-800 rounded-lg px-3 py-2 text-slate-100"
            >
              <option value="tfidf">TF-IDF Baseline (Sparse)</option>
              <option value="faiss">FAISS (Fast IP / Cosine)</option>
              <option value="chromadb">ChromaDB (Persistent + Filtered)</option>
            </select>
          </div>
          <div>
            <label className="block text-slate-400 uppercase mb-1.5">Embedding Model</label>
            <select
              value={embedder}
              onChange={(e) => setEmbedder(e.target.value)}
              className="w-full bg-slate-950 border border-slate-800 rounded-lg px-3 py-2 text-slate-100"
            >
              <option value="tfidf">TF-IDF Baseline</option>
              <option value="jina_v2_base_code">Jina V2 Base Code (8192 ctx)</option>
              <option value="minilm">all-MiniLM-L6-v2 (Fast Dense)</option>
              <option value="ollama">Ollama (nomic-embed-code)</option>
            </select>
          </div>
          <div>
            <label className="block text-slate-400 uppercase mb-1.5">Chunking Strategy</label>
            <select
              value={chunkStrategy}
              onChange={(e) => setChunkStrategy(e.target.value)}
              className="w-full bg-slate-950 border border-slate-800 rounded-lg px-3 py-2 text-slate-100"
            >
              <option value="structure_aware">1. Structure-Aware (AST Boundaries)</option>
              <option value="overlapping_window">2. Overlapping Fixed-Window (256 tok)</option>
              <option value="semantic">3. Semantic Breakpoint Chunking</option>
            </select>
          </div>
        </div>
      </div>

      {/* Search Form */}
      <form onSubmit={handleSearch} className="bg-slate-900 border border-slate-800 rounded-xl p-6 space-y-4">
        <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
          <div className="md:col-span-3">
            <label className="block text-xs font-semibold text-slate-400 uppercase tracking-wider mb-2">
              Semantic Search Query
            </label>
            <div className="relative">
              <Search className="w-4 h-4 text-slate-400 absolute left-3.5 top-3" />
              <input
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="e.g. request context local proxy dispatch..."
                className="w-full bg-slate-950 border border-slate-800 rounded-lg pl-10 pr-4 py-2 text-sm text-slate-100 focus:outline-none focus:border-indigo-500"
              />
            </div>
          </div>
          <div>
            <label className="block text-xs font-semibold text-slate-400 uppercase tracking-wider mb-2">
              Top-K Chunks
            </label>
            <select
              value={topK}
              onChange={(e) => setTopK(Number(e.target.value))}
              className="w-full bg-slate-950 border border-slate-800 rounded-lg px-4 py-2 text-sm text-slate-100 focus:outline-none focus:border-indigo-500"
            >
              <option value={3}>Top 3</option>
              <option value={5}>Top 5</option>
              <option value={10}>Top 10</option>
            </select>
          </div>
        </div>

        {/* Metadata Filters */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs font-mono">
          <div>
            <label className="flex items-center gap-1.5 text-slate-400 uppercase mb-1.5">
              <Filter className="w-3.5 h-3.5" /> Filter by File Path (Optional)
            </label>
            <input
              type="text"
              value={filterFilePath}
              onChange={(e) => setFilterFilePath(e.target.value)}
              placeholder="e.g. src/flask/ctx.py"
              className="w-full bg-slate-950 border border-slate-800 rounded-lg px-3 py-2 text-slate-100"
            />
          </div>
          <div>
            <label className="flex items-center gap-1.5 text-slate-400 uppercase mb-1.5">
              <Filter className="w-3.5 h-3.5" /> Filter by Entity Type (Optional)
            </label>
            <select
              value={filterType}
              onChange={(e) => setFilterType(e.target.value)}
              className="w-full bg-slate-950 border border-slate-800 rounded-lg px-3 py-2 text-slate-100"
            >
              <option value="">All Entity Types</option>
              <option value="function">function</option>
              <option value="class">class</option>
              <option value="endpoint">endpoint</option>
              <option value="variable">variable</option>
              <option value="window_chunk">window_chunk</option>
              <option value="semantic_chunk">semantic_chunk</option>
            </select>
          </div>
        </div>

        <button
          type="submit"
          disabled={loading}
          className="px-6 py-2.5 bg-indigo-600 hover:bg-indigo-500 text-white font-semibold text-sm rounded-lg flex items-center gap-2 transition disabled:opacity-50"
        >
          <Sparkles className="w-4 h-4" /> {loading ? 'Searching Vector Space...' : 'Perform Vector Search'}
        </button>
      </form>

      {/* Results */}
      {results && (
        <div className="space-y-4">
          <div className="flex items-center justify-between">
            <h3 className="text-lg font-bold text-white">Retrieved Vector Matches ({results.count})</h3>
            <span className="text-xs font-mono text-slate-400">
              {results.kb_stats?.embedder} ({results.kb_stats?.embedder_driver_mode}) &bull; {results.kb_stats?.chunk_strategy}
            </span>
          </div>

          <div className="space-y-4">
            {results.results.map((item, idx) => (
              <div key={idx} className="bg-slate-900 border border-slate-800 rounded-xl p-5 space-y-3">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-3">
                    <span className="w-7 h-7 rounded-full bg-indigo-500/10 border border-indigo-500/30 text-indigo-400 font-bold text-xs flex items-center justify-center font-mono">
                      #{idx + 1}
                    </span>
                    <div>
                      <h4 className="font-mono font-bold text-white">{item.name}</h4>
                      <div className="text-xs font-mono text-slate-400">{item.file_path}</div>
                    </div>
                  </div>
                  <div className="flex items-center gap-3">
                    <span className="px-2.5 py-1 bg-emerald-500/10 text-emerald-400 border border-emerald-500/30 rounded text-xs font-mono font-bold">
                      Score: {item.similarity_score}
                    </span>
                    <span className="px-2.5 py-1 bg-slate-800 text-slate-300 rounded text-xs font-mono uppercase">
                      {item.type}
                    </span>
                  </div>
                </div>

                {item.signature && (
                  <div className="bg-slate-950 p-2.5 rounded border border-slate-800 text-xs font-mono text-indigo-300">
                    {item.signature}
                  </div>
                )}

                <div className="bg-slate-950/60 p-3 rounded border border-slate-800/80 text-xs font-mono text-slate-400">
                  {item.snippet}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
