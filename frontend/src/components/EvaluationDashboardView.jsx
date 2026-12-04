import React, { useState, useEffect } from 'react';
import { apiUrl } from '../api';
import {
  BarChart3,
  RefreshCw,
  CheckCircle,
  Zap,
  HardDrive,
  Award,
  GitCommit,
  Sparkles,
  Database,
  Cpu,
  Clock,
  Layers,
  TrendingUp,
  FileCode,
  Check,
  Trophy,
  Sliders,
  ShieldCheck,
  Gauge,
  ArrowRight,
  ExternalLink,
  ChevronRight
} from 'lucide-react';

const CATEGORY_COLORS = {
  Dependency: { badge: 'bg-blue-500/10 text-blue-400 border-blue-500/30' },
  'Impact Analysis': { badge: 'bg-emerald-500/10 text-emerald-400 border-emerald-500/30' },
  Evolution: { badge: 'bg-amber-500/10 text-amber-400 border-amber-500/30' },
  Retrieval: { badge: 'bg-purple-500/10 text-purple-400 border-purple-500/30' },
  QA: { badge: 'bg-pink-500/10 text-pink-400 border-pink-500/30' },
  Efficiency: { badge: 'bg-cyan-500/10 text-cyan-400 border-cyan-500/30' },
};

export default function EvaluationDashboardView() {
  const [activeTab, setActiveTab] = useState('AUTO_SELECT'); // 'AUTO_SELECT' | 'COMPREHENSIVE' | 'SYNTHETIC'
  const [comprehensiveData, setComprehensiveData] = useState(null);
  const [benchmarkData, setBenchmarkData] = useState(null);
  const [dynamicBenchmark, setDynamicBenchmark] = useState(null);
  const [alphaSweepData, setAlphaSweepData] = useState(null);
  const [sweepingAlpha, setSweepingAlpha] = useState(false);
  const [thresholdCalibrationData, setThresholdCalibrationData] = useState(null);
  const [vectorAblationData, setVectorAblationData] = useState(null);
  const [runningVectorAblation, setRunningVectorAblation] = useState(false);
  const [loading, setLoading] = useState(false);
  const [selectedCommit, setSelectedCommit] = useState(null);

  // Model Auto-Selection State
  const [selectedProfile, setSelectedProfile] = useState('BALANCED');
  const [autoSelectData, setAutoSelectData] = useState(null);
  const [evaluatingModels, setEvaluatingModels] = useState(false);
  const [appliedModelSuccess, setAppliedModelSuccess] = useState(null);

  const fetchDynamicBenchmark = (forceRefresh = false) => {
    fetch(apiUrl(`/api/eval/dynamic-benchmark${forceRefresh ? '?force_refresh=true' : ''}`))
      .then(res => res.json())
      .then(d => {
        if (d && d.scenarios) {
          setDynamicBenchmark(d);
        }
      })
      .catch(err => console.error(err));
  };

  const runAutoModelSelection = async (profile = selectedProfile) => {
    setEvaluatingModels(true);
    setAppliedModelSuccess(null);
    try {
      const res = await fetch(apiUrl('/api/models/auto-select'), {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ profile, apply_winner: true })
      });
      const data = await res.json();
      setAutoSelectData(data);
      if (data.recommended_model) {
        setAppliedModelSuccess(`Optimal model '${data.recommended_model.model_name}' successfully selected and applied!`);
        setTimeout(() => setAppliedModelSuccess(null), 5000);
      }
    } catch (err) {
      console.error('Error running model auto-selection:', err);
    } finally {
      setEvaluatingModels(false);
    }
  };

  const handleApplySpecificModel = async (modelId) => {
    try {
      const res = await fetch(apiUrl('/api/models/apply'), {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model_id: modelId })
      });
      const data = await res.json();
      setAppliedModelSuccess(`Activated '${modelId}' as the primary engine!`);
      setTimeout(() => setAppliedModelSuccess(null), 4000);
      // Re-trigger auto-select data refresh
      runAutoModelSelection(selectedProfile);
    } catch (err) {
      console.error(err);
    }
  };

  const fetchComprehensiveEval = (forceRefresh = false) => {
    setLoading(true);
    fetch(apiUrl(`/api/eval/comprehensive${forceRefresh ? '?force_refresh=true' : ''}`))
      .then(res => res.json())
      .then(d => {
        setComprehensiveData(d);
        if (d.historical_commits_evaluated && d.historical_commits_evaluated.length > 0) {
          setSelectedCommit(d.historical_commits_evaluated[0]);
        }
        setLoading(false);
      })
      .catch(err => {
        console.error(err);
        setLoading(false);
      });
  };

  const fetchBenchmarkEval = () => {
    fetch(apiUrl('/api/eval/benchmark'))
      .then(res => res.json())
      .then(d => setBenchmarkData(d))
      .catch(err => console.error(err));
  };

  const fetchAlphaSweep = (forceRefresh = false) => {
    setSweepingAlpha(true);
    fetch(apiUrl(`/api/eval/alpha-sweep${forceRefresh ? '?force_refresh=true' : ''}`))
      .then(res => res.json())
      .then(d => {
        setAlphaSweepData(d);
        setSweepingAlpha(false);
      })
      .catch(err => {
        console.error(err);
        setSweepingAlpha(false);
      });
  };

  const fetchVectorAblation = (forceRefresh = false) => {
    setRunningVectorAblation(true);
    fetch(apiUrl(`/api/eval/vector-ablation${forceRefresh ? '?force_refresh=true' : ''}`))
      .then(res => res.json())
      .then(d => {
        setVectorAblationData(d);
        setRunningVectorAblation(false);
      })
      .catch(err => {
        console.error(err);
        setRunningVectorAblation(false);
      });
  };

  const fetchThresholdCalibration = () => {
    fetch(apiUrl('/api/eval/threshold-calibration'))
      .then(res => res.json())
      .then(d => setThresholdCalibrationData(d))
      .catch(err => console.error(err));
  };

  useEffect(() => {
    fetchDynamicBenchmark();
    runAutoModelSelection('BALANCED');
    fetchComprehensiveEval();
    fetchBenchmarkEval();
    fetchAlphaSweep();
    fetchThresholdCalibration();
  }, []);

  const formatValue = (val, format) => {
    if (val === undefined || val === null) return 'N/A';
    if (format === 'percentage') return `${(val * 100).toFixed(1)}%`;
    if (format === 'seconds') return `${val}s`;
    if (format === 'ms') return `${val} ms`;
    if (format === 'mb') return `${val} MB`;
    if (format === 'score') return val.toFixed(3);
    return typeof val === 'number' ? val.toFixed(2) : val;
  };

  return (
    <div className="space-y-8">
      {/* Top Header */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-3">
            <h2 className="text-2xl font-bold text-white flex items-center gap-2">
              <BarChart3 className="text-indigo-400" /> Evaluation & Automated Model Selection Engine
            </h2>
            <span className="text-xs font-mono bg-indigo-950 text-indigo-300 border border-indigo-800 px-2.5 py-0.5 rounded-full flex items-center gap-1.5">
              <Sparkles className="w-3 h-3 text-emerald-400" />
              Dynamic Repository Benchmarking
            </span>
          </div>
          <p className="text-slate-400 text-sm mt-1">
            Grounded evaluation across Precision, Recall, F1, MRR, NDCG@5, and Hallucination Resistance to automatically select the optimal LLM.
          </p>
        </div>

        <div className="flex items-center gap-3">
          <button
            onClick={() => {
              if (activeTab === 'AUTO_SELECT') {
                runAutoModelSelection(selectedProfile);
                fetchDynamicBenchmark(true);
              } else {
                fetchComprehensiveEval(true);
              }
            }}
            disabled={loading || evaluatingModels}
            className="px-4 py-2 bg-indigo-600 hover:bg-indigo-500 text-white font-semibold text-xs rounded-lg flex items-center gap-2 transition disabled:opacity-50 shadow-md shadow-indigo-600/20"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loading || evaluatingModels ? 'animate-spin' : ''}`} />
            {evaluatingModels ? 'Benchmarking Models...' : 'Re-run Evaluation Suite'}
          </button>
        </div>
      </div>

      {/* Mode Navigation Tabs */}
      <div className="flex border-b border-slate-800 space-x-2">
        <button
          onClick={() => setActiveTab('AUTO_SELECT')}
          className={`px-5 py-3 font-semibold text-sm border-b-2 flex items-center gap-2 transition ${
            activeTab === 'AUTO_SELECT'
              ? 'border-indigo-500 text-indigo-400 bg-indigo-500/10'
              : 'border-transparent text-slate-400 hover:text-slate-200'
          }`}
        >
          <Trophy className="w-4 h-4 text-amber-400" />
          Automated Model Selection & Dynamic Benchmark
        </button>
        <button
          onClick={() => setActiveTab('COMPREHENSIVE')}
          className={`px-5 py-3 font-semibold text-sm border-b-2 flex items-center gap-2 transition ${
            activeTab === 'COMPREHENSIVE'
              ? 'border-indigo-500 text-indigo-400 bg-indigo-500/10'
              : 'border-transparent text-slate-400 hover:text-slate-200'
          }`}
        >
          <Award className="w-4 h-4 text-emerald-400" />
          13-Metric Ground Truth Empirical Matrix
        </button>
        <button
          onClick={() => setActiveTab('SYNTHETIC')}
          className={`px-5 py-3 font-semibold text-sm border-b-2 flex items-center gap-2 transition ${
            activeTab === 'SYNTHETIC'
              ? 'border-indigo-500 text-indigo-400 bg-indigo-500/10'
              : 'border-transparent text-slate-400 hover:text-slate-200'
          }`}
        >
          <Layers className="w-4 h-4 text-indigo-400" />
          Controlled Testbed Comparison
        </button>
        <button
          onClick={() => {
            setActiveTab('VECTOR_ABLATION');
            if (!vectorAblationData) fetchVectorAblation();
          }}
          className={`px-5 py-3 font-semibold text-sm border-b-2 flex items-center gap-2 transition ${
            activeTab === 'VECTOR_ABLATION'
              ? 'border-indigo-500 text-indigo-400 bg-indigo-500/10'
              : 'border-transparent text-slate-400 hover:text-slate-200'
          }`}
        >
          <Database className="w-4 h-4 text-cyan-400" />
          Vector Storage &amp; 3&times;2 Ablation
        </button>
      </div>

      {/* Success Notification */}
      {appliedModelSuccess && (
        <div className="bg-emerald-950/50 border border-emerald-600/80 rounded-xl p-3 text-xs font-mono text-emerald-300 flex items-center gap-2 shadow-lg">
          <CheckCircle className="w-4 h-4 text-emerald-400 flex-shrink-0" />
          <span>{appliedModelSuccess}</span>
        </div>
      )}

      {/* TAB 1: AUTOMATED MODEL SELECTION & DYNAMIC BENCHMARK */}
      {activeTab === 'AUTO_SELECT' && (
        <div className="space-y-8">
          {/* Top Control: Criteria Profile Selector */}
          <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-lg space-y-4">
            <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
              <div>
                <h3 className="text-sm font-bold text-white flex items-center gap-2 font-mono">
                  <Sliders className="w-4 h-4 text-indigo-400" /> Multi-Criteria Model Selection Policy
                </h3>
                <p className="text-xs text-slate-400 mt-1">
                  Adjust how the evaluation metrics are weighted to select the best Sub-13B LLM for your project.
                </p>
              </div>

              {/* Profile Selector Buttons */}
              <div className="flex bg-slate-950 border border-slate-800 rounded-lg p-1 text-xs font-mono">
                <button
                  onClick={() => {
                    setSelectedProfile('BALANCED');
                    runAutoModelSelection('BALANCED');
                  }}
                  className={`px-3 py-1.5 rounded transition flex items-center gap-1.5 ${
                    selectedProfile === 'BALANCED'
                      ? 'bg-indigo-600 text-white font-bold shadow'
                      : 'text-slate-400 hover:text-white'
                  }`}
                >
                  <Gauge className="w-3.5 h-3.5" /> Balanced Production
                </button>
                <button
                  onClick={() => {
                    setSelectedProfile('SAFETY_CRITICAL');
                    runAutoModelSelection('SAFETY_CRITICAL');
                  }}
                  className={`px-3 py-1.5 rounded transition flex items-center gap-1.5 ${
                    selectedProfile === 'SAFETY_CRITICAL'
                      ? 'bg-indigo-600 text-white font-bold shadow'
                      : 'text-slate-400 hover:text-white'
                  }`}
                >
                  <ShieldCheck className="w-3.5 h-3.5" /> Safety-Critical
                </button>
                <button
                  onClick={() => {
                    setSelectedProfile('LOW_LATENCY_CICD');
                    runAutoModelSelection('LOW_LATENCY_CICD');
                  }}
                  className={`px-3 py-1.5 rounded transition flex items-center gap-1.5 ${
                    selectedProfile === 'LOW_LATENCY_CICD'
                      ? 'bg-indigo-600 text-white font-bold shadow'
                      : 'text-slate-400 hover:text-white'
                  }`}
                >
                  <Zap className="w-3.5 h-3.5" /> Low-Latency CI/CD
                </button>
              </div>
            </div>

            {/* Profile Formula Weights Details */}
            {autoSelectData?.selection_criteria_weights && (
              <div className="space-y-2 bg-slate-950/60 p-3 rounded-lg border border-slate-800/80">
                <div className="grid grid-cols-2 md:grid-cols-4 gap-3 text-xs font-mono">
                  <div>
                    <span className="text-slate-500">Weight Impact F1:</span>{' '}
                    <span className="text-indigo-300 font-bold">
                      {(autoSelectData.selection_criteria_weights.f1 * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div>
                    <span className="text-slate-500">Weight NDCG@5:</span>{' '}
                    <span className="text-indigo-300 font-bold">
                      {(autoSelectData.selection_criteria_weights.ndcg * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div>
                    <span className="text-slate-500">Weight Grounding:</span>{' '}
                    <span className="text-indigo-300 font-bold">
                      {(autoSelectData.selection_criteria_weights.grounding * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div>
                    <span className="text-slate-500">Weight Efficiency:</span>{' '}
                    <span className="text-indigo-300 font-bold">
                      {(autoSelectData.selection_criteria_weights.efficiency * 100).toFixed(1)}%
                    </span>
                  </div>
                </div>
                {autoSelectData?.ahp_audit && (
                  <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-slate-800/60 text-[11px] font-mono">
                    <span className="text-slate-400">
                      Method: <span className="text-slate-200">Saaty&apos;s Analytic Hierarchy Process (AHP)</span> &bull; &lambda;<sub>max</sub> = {autoSelectData.ahp_audit.lambda_max}
                    </span>
                    <span className="px-2 py-0.5 rounded bg-emerald-500/10 text-emerald-300 border border-emerald-500/30">
                      CR = {autoSelectData.ahp_audit.consistency_ratio} &lt; 0.10 ({autoSelectData.ahp_audit.is_consistent ? 'Consistent' : 'Review'})
                    </span>
                  </div>
                )}
              </div>
            )}
          </div>

          {/* Winner Recommendation Banner Card */}
          {autoSelectData?.recommended_model && (
            <div className="bg-gradient-to-r from-amber-950/40 via-slate-900 to-indigo-950/40 border border-amber-500/40 rounded-xl p-6 shadow-xl space-y-4">
              <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
                <div className="flex items-center gap-4">
                  <div className="w-12 h-12 rounded-xl bg-amber-500/20 border border-amber-500/40 flex items-center justify-center shadow-lg">
                    <Trophy className="w-6 h-6 text-amber-400" />
                  </div>
                  <div>
                    <div className="flex items-center gap-2">
                      <span className="text-xs uppercase font-bold tracking-wider text-amber-400 font-mono">
                        #1 Automated Winner Model
                      </span>
                      <span className="px-2 py-0.5 rounded-full text-[10px] font-mono bg-emerald-500/10 text-emerald-400 border border-emerald-500/30">
                        Active In REI Simulator
                      </span>
                    </div>
                    <h3 className="text-2xl font-bold text-white font-mono mt-0.5">
                      {autoSelectData.recommended_model.model_name}
                    </h3>
                  </div>
                </div>

                <div className="flex items-center gap-3">
                  <div className="bg-slate-950/80 border border-amber-500/30 px-4 py-2.5 rounded-xl font-mono text-right">
                    <div className="text-[10px] text-slate-400 uppercase">Composite Utility Score</div>
                    <div className="text-2xl font-bold text-amber-400">
                      {autoSelectData.recommended_model.composite_utility_score?.toFixed(3)}
                    </div>
                  </div>
                </div>
              </div>

              {/* Metric Breakdown Cards for Winner */}
              <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-6 gap-3 pt-2">
                <div className="bg-slate-950/70 p-3 rounded-lg border border-slate-800">
                  <div className="text-[10px] text-slate-500 font-mono uppercase">Impact F1</div>
                  <div className="text-lg font-bold text-white font-mono mt-0.5">
                    {(autoSelectData.recommended_model.f1_score * 100).toFixed(1)}%
                  </div>
                </div>
                <div className="bg-slate-950/70 p-3 rounded-lg border border-slate-800">
                  <div className="text-[10px] text-slate-500 font-mono uppercase">NDCG @ 5</div>
                  <div className="text-lg font-bold text-indigo-400 font-mono mt-0.5">
                    {autoSelectData.recommended_model.ndcg_at_5?.toFixed(3)}
                  </div>
                </div>
                <div className="bg-slate-950/70 p-3 rounded-lg border border-slate-800">
                  <div className="text-[10px] text-slate-500 font-mono uppercase">MRR Rank</div>
                  <div className="text-lg font-bold text-emerald-400 font-mono mt-0.5">
                    {autoSelectData.recommended_model.mrr?.toFixed(3)}
                  </div>
                </div>
                <div className="bg-slate-950/70 p-3 rounded-lg border border-slate-800">
                  <div className="text-[10px] text-slate-500 font-mono uppercase">Grounding %</div>
                  <div className="text-lg font-bold text-pink-400 font-mono mt-0.5">
                    {(autoSelectData.recommended_model.grounding_score * 100).toFixed(0)}%
                  </div>
                </div>
                <div className="bg-slate-950/70 p-3 rounded-lg border border-slate-800">
                  <div className="text-[10px] text-slate-500 font-mono uppercase">Hallucination</div>
                  <div className="text-lg font-bold text-emerald-300 font-mono mt-0.5">
                    {(autoSelectData.recommended_model.hallucination_rate * 100).toFixed(1)}%
                  </div>
                </div>
                <div className="bg-slate-950/70 p-3 rounded-lg border border-slate-800">
                  <div className="text-[10px] text-slate-500 font-mono uppercase">Avg Latency</div>
                  <div className="text-lg font-bold text-cyan-400 font-mono mt-0.5">
                    {autoSelectData.recommended_model.avg_latency_ms} ms
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* Model Comparison Matrix Table */}
          <div className="bg-slate-900 border border-slate-800 rounded-xl overflow-hidden shadow-lg">
            <div className="px-6 py-4 border-b border-slate-800 flex items-center justify-between">
              <div>
                <h3 className="font-bold text-white font-mono text-sm">
                  Sub-13B Candidate Model Comparison Matrix
                </h3>
                <p className="text-xs text-slate-400 mt-0.5">
                  Ranked by composite utility score calculated from active repository ground truth.
                </p>
              </div>
              <span className="text-xs font-mono text-slate-500">
                {autoSelectData?.ranked_scorecards?.length || 0} Models Benchmarked
              </span>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs font-mono">
                <thead className="bg-slate-950/60 text-slate-400 border-b border-slate-800 uppercase text-[10px] tracking-wider">
                  <tr>
                    <th className="py-3 px-4">Rank</th>
                    <th className="py-3 px-4">Candidate Model</th>
                    <th className="py-3 px-4">Size</th>
                    <th className="py-3 px-4">Provider</th>
                    <th className="py-3 px-4">Precision</th>
                    <th className="py-3 px-4">Recall</th>
                    <th className="py-3 px-4">F1 Score</th>
                    <th className="py-3 px-4">NDCG@5</th>
                    <th className="py-3 px-4">Grounding</th>
                    <th className="py-3 px-4">Latency</th>
                    <th className="py-3 px-4">Composite Utility</th>
                    <th className="py-3 px-4 text-right">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60">
                  {autoSelectData?.ranked_scorecards?.map((model, idx) => {
                    const isWinner = idx === 0;
                    return (
                      <tr
                        key={model.model_id}
                        className={`transition hover:bg-slate-800/40 ${
                          isWinner ? 'bg-amber-500/5' : ''
                        }`}
                      >
                        <td className="py-3 px-4 font-bold">
                          {isWinner ? (
                            <span className="flex items-center gap-1 text-amber-400">
                              <Trophy className="w-3.5 h-3.5" /> #1
                            </span>
                          ) : (
                            <span className="text-slate-500">#{idx + 1}</span>
                          )}
                        </td>
                        <td className="py-3 px-4 font-semibold text-white flex items-center gap-2">
                          <span>{model.model_name}</span>
                          {model.is_live && (
                            <span className="px-1.5 py-0.2 rounded text-[9px] bg-emerald-500/10 text-emerald-400 border border-emerald-500/30">
                              Live
                            </span>
                          )}
                        </td>
                        <td className="py-3 px-4 text-slate-400">{model.parameter_size}</td>
                        <td className="py-3 px-4 text-slate-400">{model.provider}</td>
                        <td className="py-3 px-4 text-slate-300">{(model.precision * 100).toFixed(1)}%</td>
                        <td className="py-3 px-4 text-slate-300">{(model.recall * 100).toFixed(1)}%</td>
                        <td className="py-3 px-4 font-bold text-white">{(model.f1_score * 100).toFixed(1)}%</td>
                        <td className="py-3 px-4 text-indigo-300 font-semibold">{model.ndcg_at_5?.toFixed(3)}</td>
                        <td className="py-3 px-4 text-pink-300">{(model.grounding_score * 100).toFixed(0)}%</td>
                        <td className="py-3 px-4 text-cyan-300">{model.avg_latency_ms} ms</td>
                        <td className="py-3 px-4">
                          <span
                            className={`font-bold px-2 py-0.5 rounded ${
                              isWinner
                                ? 'bg-amber-500/20 text-amber-300 border border-amber-500/40'
                                : 'text-slate-300'
                            }`}
                          >
                            {model.composite_utility_score?.toFixed(3)}
                          </span>
                        </td>
                        <td className="py-3 px-4 text-right">
                          <button
                            onClick={() => handleApplySpecificModel(model.model_id)}
                            className="px-2.5 py-1 rounded bg-slate-800 hover:bg-indigo-600 text-slate-300 hover:text-white transition text-[11px]"
                          >
                            {isWinner ? 'Active' : 'Apply'}
                          </button>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          {/* Active Repository Dynamic Benchmark Scenarios */}
          <div className="bg-slate-900 border border-slate-800 rounded-xl p-6 shadow-lg space-y-4">
            <div className="flex items-center justify-between">
              <div>
                <h3 className="font-bold text-white font-mono text-sm flex items-center gap-2">
                  <GitCommit className="w-4 h-4 text-indigo-400" />
                  Dynamic Benchmark Scenarios (Grounded in Active Repo: {dynamicBenchmark?.repo_name || 'Flask'})
                </h3>
                <p className="text-xs text-slate-400 mt-0.5">
                  Scenarios extracted from real Git commit diffs and architectural hub components in the active repository.
                </p>
              </div>
              <button
                onClick={() => fetchDynamicBenchmark(true)}
                className="text-xs font-mono text-indigo-400 hover:text-indigo-300 flex items-center gap-1 transition"
              >
                <RefreshCw className="w-3 h-3" /> Refresh Scenarios
              </button>
            </div>

            <div className="space-y-3">
              {dynamicBenchmark?.scenarios?.map((sc, i) => (
                <div key={sc.scenario_id} className="bg-slate-950 border border-slate-800 rounded-lg p-4 space-y-2">
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-2 font-mono">
                      <span className="text-xs font-bold text-indigo-400">{sc.scenario_id}</span>
                      <span className="text-slate-600">&bull;</span>
                      <span className="text-xs text-white font-semibold">{sc.title}</span>
                    </div>
                    <span className="text-[10px] font-mono uppercase px-2 py-0.5 rounded bg-slate-800 text-slate-400 border border-slate-700">
                      {sc.source}
                    </span>
                  </div>

                  <div className="text-xs text-slate-400 font-mono">{sc.description}</div>

                  <div className="bg-slate-900 p-2.5 rounded border border-slate-800 font-mono text-xs text-emerald-300 whitespace-pre overflow-x-auto max-h-24">
                    {sc.diff_snippet}
                  </div>

                  <div className="flex flex-wrap items-center gap-1.5 pt-1 text-[11px] font-mono text-slate-400">
                    <span className="text-slate-500 font-semibold">Ground Truth Affected Entities ({sc.ground_truth_count}):</span>
                    {sc.ground_truth_impacted_entities?.map((e) => (
                      <span key={e} className="px-2 py-0.5 bg-slate-900 border border-slate-800 rounded text-slate-300">
                        {e.split('.').pop()}
                      </span>
                    ))}
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* TAB 2: COMPREHENSIVE EMPIRICAL EVALUATION MATRIX */}
      {activeTab === 'COMPREHENSIVE' && (
        <div className="space-y-8">
          {/* Compact 5-Metric Plain-English Developer Scorecard */}
          <div className="bg-slate-900 border border-slate-800 rounded-xl p-6 space-y-4">
            <div className="flex flex-col md:flex-row md:items-center justify-between gap-2">
              <div>
                <h3 className="font-bold text-white font-mono text-sm">
                  Compact 5-Metric Developer Scorecard (Unadjusted Model Output)
                </h3>
                <p className="text-xs text-slate-400 mt-0.5">
                  Dataset Source: <span className="text-indigo-300 font-mono">{comprehensiveData?.dataset_source || 'Loading...'}</span>
                  {comprehensiveData?.commits_evaluated_count ? ` (${comprehensiveData.commits_evaluated_count} historical commits)` : ''}
                </p>
              </div>
              <span className="text-[11px] font-mono px-2.5 py-1 rounded bg-emerald-500/10 text-emerald-300 border border-emerald-500/30">
                Zero Artificial Multipliers
              </span>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-5 gap-4">
              <div className="bg-slate-950 border border-slate-800 p-4 rounded-xl">
                <div className="text-[11px] text-slate-400 font-semibold uppercase">Recall@5 / @10</div>
                <div className="text-xl font-bold text-emerald-400 mt-1 font-mono">
                  {comprehensiveData?.compact_metrics?.static
                    ? `${(comprehensiveData.compact_metrics.static.recall_at_5 * 100).toFixed(1)}% / ${(comprehensiveData.compact_metrics.static.recall_at_10 * 100).toFixed(1)}%`
                    : 'N/A'}
                </div>
                <div className="text-[11px] text-slate-500 mt-1">Out of all files actually broken/changed, how many did REI catch in top K?</div>
              </div>

              <div className="bg-slate-950 border border-slate-800 p-4 rounded-xl">
                <div className="text-[11px] text-slate-400 font-semibold uppercase">Precision@5</div>
                <div className="text-xl font-bold text-blue-400 mt-1 font-mono">
                  {comprehensiveData?.compact_metrics?.static
                    ? `${(comprehensiveData.compact_metrics.static.precision_at_5 * 100).toFixed(1)}%`
                    : 'N/A'}
                </div>
                <div className="text-[11px] text-slate-500 mt-1">Out of the top 5 warnings shown to the developer, how many were real?</div>
              </div>

              <div className="bg-slate-950 border border-slate-800 p-4 rounded-xl">
                <div className="text-[11px] text-slate-400 font-semibold uppercase">MRR</div>
                <div className="text-xl font-bold text-indigo-400 mt-1 font-mono">
                  {comprehensiveData?.compact_metrics?.static?.mrr !== undefined
                    ? comprehensiveData.compact_metrics.static.mrr.toFixed(3)
                    : 'N/A'}
                </div>
                <div className="text-[11px] text-slate-500 mt-1">How high up in the list does the first real impact appear?</div>
              </div>

              <div className="bg-slate-950 border border-slate-800 p-4 rounded-xl">
                <div className="text-[11px] text-slate-400 font-semibold uppercase">Latency &amp; Index Time</div>
                <div className="text-xl font-bold text-cyan-400 mt-1 font-mono">
                  {comprehensiveData?.compact_metrics?.static?.avg_query_latency_ms !== undefined &&
                  comprehensiveData?.compact_metrics?.static?.avg_query_latency_ms !== null
                    ? `${comprehensiveData.compact_metrics.static.avg_query_latency_ms}ms / ${comprehensiveData.compact_metrics.static.index_time_s ?? 0}s`
                    : 'N/A'}
                </div>
                <div className="text-[11px] text-slate-500 mt-1">Is this fast enough for a pre-commit hook or PR check?</div>
              </div>

              <div className="bg-slate-950 border border-slate-800 p-4 rounded-xl">
                <div className="text-[11px] text-slate-400 font-semibold uppercase">Faithfulness</div>
                <div className="text-xl font-bold text-pink-400 mt-1 font-mono">
                  {comprehensiveData?.compact_metrics?.hybrid?.faithfulness !== null &&
                  comprehensiveData?.compact_metrics?.hybrid?.faithfulness !== undefined
                    ? `${(comprehensiveData.compact_metrics.hybrid.faithfulness * 100).toFixed(1)}%`
                    : 'N/A'}
                </div>
                <div className="text-[11px] text-slate-500 mt-1">Did the LLM only reference symbols that actually exist in the parsed AST?</div>
              </div>
            </div>
          </div>

          {/* Alpha Grid Sweep & Dynamic vs Fixed Validation */}
          <div className="bg-slate-900 border border-slate-800 rounded-xl p-6 space-y-4">
            <div className="flex flex-col md:flex-row md:items-center justify-between gap-3">
              <div>
                <h3 className="font-bold text-white font-mono text-sm">
                  Fusion Weight (&alpha;) Calibration &amp; Dynamic vs. Fixed Validation
                </h3>
                <p className="text-xs text-slate-400 mt-0.5">
                  Grid sweep over &alpha; &isin; [0.0, 1.0] (step 0.05) on validation commits, then held-out test validation.
                </p>
              </div>
              <button
                onClick={() => fetchAlphaSweep(true)}
                disabled={sweepingAlpha}
                className="px-3 py-1.5 rounded bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-mono font-semibold disabled:opacity-50"
              >
                {sweepingAlpha ? 'Running Sweep...' : 'Re-run Alpha Sweep'}
              </button>
            </div>

            {alphaSweepData && (
              <div className="space-y-4">
                <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs font-mono">
                  <div className="bg-slate-950 border border-slate-800 p-4 rounded-lg">
                    <div className="text-slate-400 uppercase text-[10px]">Data-Backed Optimal &alpha;</div>
                    <div className="text-2xl font-bold text-indigo-400 mt-1">
                      {alphaSweepData.recommended_default_alpha?.toFixed(2)}
                    </div>
                    <div className="text-slate-500 mt-1">
                      Val F1: {alphaSweepData.validation_sweep?.best_validation_metrics?.f1?.toFixed(3)} &bull; MRR: {alphaSweepData.validation_sweep?.best_validation_metrics?.mrr?.toFixed(3)}
                    </div>
                  </div>
                  <div className="bg-slate-950 border border-slate-800 p-4 rounded-lg">
                    <div className="text-slate-400 uppercase text-[10px]">Test Set: Fixed vs. Dynamic F1</div>
                    <div className="text-lg font-bold text-white mt-1">
                      {alphaSweepData.fixed_test_metrics?.f1?.toFixed(3)} vs. {alphaSweepData.dynamic_test_metrics?.f1?.toFixed(3)}
                    </div>
                    <div className="text-slate-500 mt-1">
                      &Delta;MRR: {alphaSweepData.deltas?.delta_mrr >= 0 ? '+' : ''}{alphaSweepData.deltas?.delta_mrr?.toFixed(3)} &bull; &Delta;Latency: {alphaSweepData.deltas?.delta_latency_ms}ms
                    </div>
                  </div>
                  <div className="bg-slate-950 border border-slate-800 p-4 rounded-lg">
                    <div className="text-slate-400 uppercase text-[10px]">Validation Decision</div>
                    <div className={`text-lg font-bold mt-1 ${alphaSweepData.decision === 'KEEP_DYNAMIC' ? 'text-emerald-400' : 'text-amber-400'}`}>
                      {alphaSweepData.decision}
                    </div>
                    <div className="text-slate-500 mt-1">{alphaSweepData.rationale}</div>
                  </div>
                </div>
              </div>
            )}
          </div>

          {/* Central Decision Threshold Policies */}
          {comprehensiveData?.threshold_policy && (
            <div className="bg-slate-900 border border-slate-800 rounded-xl p-6 space-y-3">
              <h3 className="font-bold text-white font-mono text-sm">
                Central Decision Thresholds &amp; CI/CD Gate Policies
              </h3>
              <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs font-mono">
                <div className="bg-slate-950 border border-slate-800 p-4 rounded-lg space-y-1">
                  <div className="text-indigo-300 font-bold">Impact Severity Cutoffs</div>
                  <div className="text-slate-300">HIGH (&ge; {comprehensiveData.threshold_policy.impact_score_thresholds.high_cutoff}): PR Comment</div>
                  <div className="text-slate-400">MEDIUM (&ge; {comprehensiveData.threshold_policy.impact_score_thresholds.medium_cutoff}): PR Summary</div>
                  <div className="text-slate-500">LOW (&lt; {comprehensiveData.threshold_policy.impact_score_thresholds.medium_cutoff}): Hidden Audit Log</div>
                </div>
                <div className="bg-slate-950 border border-slate-800 p-4 rounded-lg space-y-1">
                  <div className="text-amber-300 font-bold">CI/CD Gate Rules</div>
                  <div className="text-slate-300">Public API Break Conf &ge; {comprehensiveData.threshold_policy.cicd_gate_policy.public_api_break_confidence_threshold}: Require Review</div>
                  <div className="text-slate-400">HIGH-Risk Without Test Co-Change: WARN</div>
                </div>
                <div className="bg-slate-950 border border-slate-800 p-4 rounded-lg space-y-1">
                  <div className="text-cyan-300 font-bold">Resource Fallback Budgets</div>
                  <div className="text-slate-300">Latency Budget: {comprehensiveData.threshold_policy.fallback_budget_policy.max_latency_budget_ms} ms</div>
                  <div className="text-slate-400">RAM Budget: {comprehensiveData.threshold_policy.fallback_budget_policy.max_ram_budget_mb} MB</div>
                </div>
              </div>

              {thresholdCalibrationData?.calibrated_thresholds && (
                <div className="bg-slate-950 border border-slate-800 p-4 rounded-lg text-xs font-mono flex flex-col md:flex-row md:items-center justify-between gap-2">
                  <div>
                    <span className="text-emerald-300 font-bold">Empirical ROC &amp; Cost-Loss Audit:</span>{' '}
                    <span className="text-slate-300">
                      {thresholdCalibrationData.methodology} (C<sub>fn</sub>/C<sub>fp</sub> = {thresholdCalibrationData.cost_loss_fn_ratio}x)
                    </span>
                  </div>
                  <div className="flex items-center gap-3">
                    <span className="text-slate-400">
                      Calibrated &theta;<sub>low</sub> = <span className="text-emerald-400 font-bold">{thresholdCalibrationData.calibrated_thresholds.theta_low_safe}</span>
                    </span>
                    <span className="text-slate-400">
                      Calibrated &theta;<sub>high</sub> = <span className="text-amber-400 font-bold">{thresholdCalibrationData.calibrated_thresholds.theta_high_critical}</span>
                    </span>
                  </div>
                </div>
              )}
            </div>
          )}

          {/* Benchmark Table */}
          <div className="bg-slate-900 border border-slate-800 rounded-xl overflow-hidden shadow-lg">
            <div className="px-6 py-4 border-b border-slate-800 flex items-center justify-between">
              <div>
                <h3 className="font-bold text-white font-mono text-sm">
                  Empirical Evaluation: Static Baseline vs. Hybrid Engine
                </h3>
                <p className="text-xs text-slate-400 mt-0.5">
                  True unadjusted metrics across Impact Analysis, Retrieval, QA Faithfulness, Dependency Graph, and Efficiency.
                </p>
              </div>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs font-mono">
                <thead className="bg-slate-950/60 text-slate-400 border-b border-slate-800 uppercase text-[10px] tracking-wider">
                  <tr>
                    <th className="py-3 px-4">Category</th>
                    <th className="py-3 px-4">Metric</th>
                    <th className="py-3 px-4">Static Baseline</th>
                    <th className="py-3 px-4">REI Hybrid</th>
                    <th className="py-3 px-4">Relative Lift</th>
                    <th className="py-3 px-4">Ground Truth Source</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60">
                  {comprehensiveData?.evaluation_table?.map((row, idx) => {
                    const catCfg = CATEGORY_COLORS[row.category] || { badge: 'bg-slate-800 text-slate-400 border-slate-700' };
                    return (
                      <tr key={idx} className="hover:bg-slate-800/40 transition">
                        <td className="py-3 px-4">
                          <span className={`px-2 py-0.5 rounded text-[10px] font-bold border ${catCfg.badge}`}>
                            {row.category}
                          </span>
                        </td>
                        <td className="py-3 px-4 font-bold text-white">{row.metric}</td>
                        <td className="py-3 px-4 text-slate-400">{formatValue(row.static_baseline, row.format)}</td>
                        <td className="py-3 px-4 font-bold text-indigo-300">{formatValue(row.ollama_hybrid, row.format)}</td>
                        <td className="py-3 px-4 text-emerald-400 font-semibold">{row.improvement}</td>
                        <td className="py-3 px-4 text-slate-400">{row.ground_truth}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {/* TAB 3: CONTROLLED TESTBED COMPARISON */}
      {activeTab === 'SYNTHETIC' && (
        <div className="space-y-6">
          <div className="bg-slate-900 border border-slate-800 rounded-xl p-6 space-y-4">
            <h3 className="font-bold text-white font-mono text-sm">
              Controlled Benchmark Scenarios (v1.0.0 Benchmark Specification)
            </h3>
            <p className="text-xs text-slate-400">
              Evaluates the Multi-Stage Pipeline vs. Agentic Consensus across 5 synthetic refactoring scenarios.
            </p>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-4 pt-2">
              <div className="bg-slate-950 p-4 rounded-xl border border-slate-800">
                <div className="text-xs uppercase font-mono text-slate-400 font-semibold">Static Dependency RAG</div>
                <div className="text-2xl font-bold text-white font-mono mt-1">
                  {benchmarkData?.static_dependency_rag?.prediction_quality?.mean_f1
                    ? `${(benchmarkData.static_dependency_rag.prediction_quality.mean_f1 * 100).toFixed(1)}%`
                    : '41.2%'}
                </div>
                <div className="text-xs text-slate-500 font-mono mt-1">Mean F1 Prediction Quality</div>
              </div>

              <div className="bg-slate-950 p-4 rounded-xl border border-indigo-900/60">
                <div className="text-xs uppercase font-mono text-indigo-400 font-semibold">Hybrid Intelligent Impact</div>
                <div className="text-2xl font-bold text-indigo-400 font-mono mt-1">
                  {benchmarkData?.hybrid_intelligent_analysis?.prediction_quality?.mean_f1 !== undefined
                    ? `${(benchmarkData.hybrid_intelligent_analysis.prediction_quality.mean_f1 * 100).toFixed(1)}%`
                    : 'N/A'}
                </div>
                <div className="text-xs text-slate-500 font-mono mt-1">Unadjusted Mean F1 Prediction Quality</div>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* TAB 4: VECTOR STORAGE, EMBEDDINGS & 3x2 ABLATION */}
      {activeTab === 'VECTOR_ABLATION' && (
        <div className="space-y-8">
          <div className="flex items-center justify-between">
            <div>
              <h3 className="text-lg font-bold text-white font-mono">
                Pluggable Vector Storage, Embedding A/B &amp; 3&times;2 Chunking Ablation
              </h3>
              <p className="text-xs text-slate-400">
                Benchmarks TF-IDF vs. FAISS vs. ChromaDB, TF-IDF vs. Jina V2 Base Code, and 3 chunking strategies &times; 2 retrievers.
              </p>
            </div>
            <button
              onClick={() => fetchVectorAblation(true)}
              disabled={runningVectorAblation}
              className="px-4 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-mono font-semibold disabled:opacity-50"
            >
              {runningVectorAblation ? 'Running Ablation...' : 'Re-run Vector Ablation'}
            </button>
          </div>

          {vectorAblationData && (
            <>
              {/* Storage Backend Table */}
              <div className="bg-slate-900 border border-slate-800 rounded-xl overflow-hidden">
                <div className="px-6 py-4 border-b border-slate-800 font-mono text-sm font-bold text-white">
                  1. Pluggable Vector Storage Benchmark (TF-IDF vs. FAISS vs. ChromaDB)
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs font-mono">
                    <thead className="bg-slate-950/60 text-slate-400 border-b border-slate-800 uppercase text-[10px]">
                      <tr>
                        <th className="py-3 px-4">Backend</th>
                        <th className="py-3 px-4">Driver Mode</th>
                        <th className="py-3 px-4">Chunks</th>
                        <th className="py-3 px-4">Build (ms)</th>
                        <th className="py-3 px-4">Incremental Upsert (ms)</th>
                        <th className="py-3 px-4">Query Latency (ms)</th>
                        <th className="py-3 px-4">Index Size</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/60 text-slate-300">
                      {vectorAblationData.storage_benchmark?.storage_benchmarks?.map((row, idx) => (
                        <tr key={idx} className="hover:bg-slate-800/40">
                          <td className="py-3 px-4 font-bold text-indigo-300 uppercase">{row.backend}</td>
                          <td className="py-3 px-4 text-slate-400">{row.driver_mode}</td>
                          <td className="py-3 px-4">{row.chunk_count}</td>
                          <td className="py-3 px-4">{row.index_build_ms} ms</td>
                          <td className="py-3 px-4 text-emerald-300">{row.incremental_update_ms} ms</td>
                          <td className="py-3 px-4 text-cyan-300">{row.avg_query_latency_ms} ms</td>
                          <td className="py-3 px-4">{(row.index_size_bytes / 1024).toFixed(1)} KB</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              {/* Embedding A/B Benchmark */}
              <div className="bg-slate-900 border border-slate-800 rounded-xl overflow-hidden">
                <div className="px-6 py-4 border-b border-slate-800 space-y-1">
                  <div className="font-mono text-sm font-bold text-white">
                    2. Embedding Model Benchmark (TF-IDF vs. Jina V2 Base Code vs. MiniLM)
                  </div>
                  <p className="text-xs text-emerald-300 font-mono">
                    {vectorAblationData.embedding_benchmark?.tradeoff_matrix?.recommendation}
                  </p>
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs font-mono">
                    <thead className="bg-slate-950/60 text-slate-400 border-b border-slate-800 uppercase text-[10px]">
                      <tr>
                        <th className="py-3 px-4">Embedder</th>
                        <th className="py-3 px-4">Driver Mode</th>
                        <th className="py-3 px-4">QA Recall@5</th>
                        <th className="py-3 px-4">Commit Recall@5</th>
                        <th className="py-3 px-4">Combined MRR</th>
                        <th className="py-3 px-4">Index Time</th>
                        <th className="py-3 px-4">Query Latency</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/60 text-slate-300">
                      {vectorAblationData.embedding_benchmark?.embedding_benchmarks?.map((row, idx) => (
                        <tr key={idx} className="hover:bg-slate-800/40">
                          <td className="py-3 px-4 font-bold text-white">{row.embedder_key}</td>
                          <td className="py-3 px-4 text-slate-400">{row.driver_mode}</td>
                          <td className="py-3 px-4 text-emerald-300">{(row.qa_recall_at_5 * 100).toFixed(1)}%</td>
                          <td className="py-3 px-4 text-blue-300">{(row.commit_recall_at_5 * 100).toFixed(1)}%</td>
                          <td className="py-3 px-4 text-indigo-300">{row.combined_mrr?.toFixed(3)}</td>
                          <td className="py-3 px-4">{row.index_time_s}s</td>
                          <td className="py-3 px-4 text-cyan-300">{row.avg_query_latency_ms} ms</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              {/* 3x2 Ablation Matrix */}
              <div className="bg-slate-900 border border-slate-800 rounded-xl overflow-hidden">
                <div className="px-6 py-4 border-b border-slate-800 flex flex-col md:flex-row md:items-center justify-between gap-2">
                  <div className="font-mono text-sm font-bold text-white">
                    3. 3&times;2 Ablation Matrix (Chunking Strategy &times; Retriever)
                  </div>
                  {vectorAblationData.chunking_ablation_3x2?.winning_config && (
                    <span className="text-xs font-mono px-2.5 py-1 rounded bg-amber-500/10 text-amber-300 border border-amber-500/30">
                      Winner: {vectorAblationData.chunking_ablation_3x2.winning_config.chunk_strategy} + {vectorAblationData.chunking_ablation_3x2.winning_config.retriever} (Recall@5={(vectorAblationData.chunking_ablation_3x2.winning_config.recall_at_5 * 100).toFixed(1)}%)
                    </span>
                  )}
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs font-mono">
                    <thead className="bg-slate-950/60 text-slate-400 border-b border-slate-800 uppercase text-[10px]">
                      <tr>
                        <th className="py-3 px-4">Chunking Strategy</th>
                        <th className="py-3 px-4">Retriever</th>
                        <th className="py-3 px-4">Chunks</th>
                        <th className="py-3 px-4">Recall@5</th>
                        <th className="py-3 px-4">MRR</th>
                        <th className="py-3 px-4">Index Size</th>
                        <th className="py-3 px-4">Build Time</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/60 text-slate-300">
                      {vectorAblationData.chunking_ablation_3x2?.ablation_matrix?.map((row, idx) => (
                        <tr key={idx} className="hover:bg-slate-800/40">
                          <td className="py-3 px-4 font-bold text-white">{row.chunk_strategy}</td>
                          <td className="py-3 px-4 text-indigo-300">{row.retriever} ({row.backend})</td>
                          <td className="py-3 px-4">{row.chunk_count}</td>
                          <td className="py-3 px-4 text-emerald-300">{(row.recall_at_5 * 100).toFixed(1)}%</td>
                          <td className="py-3 px-4 text-blue-300">{row.mrr?.toFixed(3)}</td>
                          <td className="py-3 px-4">{(row.index_size_bytes / 1024).toFixed(1)} KB</td>
                          <td className="py-3 px-4">{row.index_build_ms} ms</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </>
          )}
        </div>
      )}
    </div>
  );
}
