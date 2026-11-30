import React, { useEffect, useMemo, useState } from 'react';
import {
  Area,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ComposedChart,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Award, RotateCcw, Sliders, TrendingUp } from 'lucide-react';
import { useArtifacts } from '../hooks/useArtifacts';

export default function PerformancePage() {
  const { data, loading, error } = useArtifacts(['metrics.json', 'shap_summary.json']);
  const metrics = data['metrics.json'];
  const shap = data['shap_summary.json'];

  const [threshold, setThreshold] = useState(0.19);
  const [sortKey, setSortKey] = useState('roc_auc_ovr_macro');
  const [sortAsc, setSortAsc] = useState(false);

  useEffect(() => {
    if (metrics?.holdout_metrics?.optimal_threshold !== undefined) {
      setThreshold(Number(metrics.holdout_metrics.optimal_threshold));
    }
  }, [metrics]);

  const activeSweep = useMemo(() => {
    const sweep = metrics?.threshold_sweep || [];
    if (sweep.length === 0) return null;
    let best = sweep[0];
    let bestDiff = Math.abs(sweep[0].threshold - threshold);
    for (const row of sweep) {
      const diff = Math.abs(row.threshold - threshold);
      if (diff < bestDiff) {
        best = row;
        bestDiff = diff;
      }
    }
    return best;
  }, [metrics, threshold]);

  const sortedLeaderboard = useMemo(() => {
    const rows = [...(metrics?.model_comparison || [])];
    rows.sort((a, b) => {
      const av = a.metrics?.[sortKey] ?? 0;
      const bv = b.metrics?.[sortKey] ?? 0;
      return sortAsc ? av - bv : bv - av;
    });
    return rows;
  }, [metrics, sortKey, sortAsc]);

  const shapChartData = useMemo(() => {
    return (shap?.global_importance || []).slice(0, 12).map((item) => ({
      feature: item.feature,
      importance: item.mean_abs_shap,
      share: Number((item.normalized_importance * 100).toFixed(1)),
      direction: item.direction,
    }));
  }, [shap]);

  const calibrationData = useMemo(() => {
    const pts = (metrics?.calibration_curve || []).map((p) => ({
      pred: p.mean_predicted_prob,
      actual: p.fraction_of_positives,
      ideal: p.mean_predicted_prob,
      count: p.bin_count,
    }));
    return pts;
  }, [metrics]);

  if (loading) {
    return (
      <div className="space-y-4">
        <div className="h-24 bg-white rounded-xl border border-slate-200 animate-pulse" />
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div className="h-72 bg-white rounded-xl border border-slate-200 animate-pulse" />
          <div className="h-72 bg-white rounded-xl border border-slate-200 animate-pulse" />
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="bg-rose-50 border border-rose-200 text-rose-800 p-4 rounded-xl text-sm">
        Failed to load performance artifacts: {error}
      </div>
    );
  }

  const hm = metrics.holdout_metrics;
  const optThreshold = Number(hm.optimal_threshold);
  const winnerName = metrics.metadata?.model_name;

  const kpis = [
    { label: 'ROC-AUC (Screening)', value: hm.roc_auc.toFixed(4), sub: `Multiclass ${hm.multiclass.roc_auc_ovr_macro.toFixed(4)}` },
    { label: 'PR-AUC (Avg Prec)', value: hm.pr_auc.toFixed(4), sub: 'Prevalence 0.4000' },
    { label: 'Recall (Sensitivity)', value: `${(hm.recall * 100).toFixed(1)}%`, sub: `At thr ${optThreshold.toFixed(2)}` },
    { label: 'Specificity', value: `${(hm.specificity * 100).toFixed(1)}%`, sub: `At thr ${optThreshold.toFixed(2)}` },
    { label: 'F2-Score', value: hm.f2.toFixed(4), sub: `F1 ${hm.f1.toFixed(4)}` },
    { label: 'Brier Score', value: hm.brier_score.toFixed(4), sub: `ECE ${hm.ece.toFixed(4)}` },
  ];

  const handleSort = (key) => {
    if (sortKey === key) setSortAsc(!sortAsc);
    else {
      setSortKey(key);
      setSortAsc(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-xs">
        <h1 className="text-xl font-bold text-slate-900 flex items-center gap-2">
          <TrendingUp className="w-5 h-5 text-teal-600" />
          Model Performance & Diagnostics
        </h1>
        <p className="text-sm text-slate-500 mt-0.5">
          Holdout evaluation across {metrics.metadata.test_rows.toLocaleString()} untouched test records for{' '}
          <span className="font-mono font-semibold text-slate-700">{winnerName}</span>.
        </p>
      </div>

      {/* KPI Cards */}
      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
        {kpis.map((k) => (
          <div key={k.label} className="bg-white p-4 rounded-xl border border-slate-200 shadow-xs">
            <div className="text-xs font-medium text-slate-500">{k.label}</div>
            <div className="text-2xl font-bold text-slate-900 mt-1 font-mono">{k.value}</div>
            <div className="text-[11px] text-slate-400 mt-0.5">{k.sub}</div>
          </div>
        ))}
      </div>

      {/* Interactive Threshold Tuner + Confusion Matrix */}
      {activeSweep && (
        <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-xs space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-sm font-semibold text-slate-800 flex items-center gap-1.5">
                <Sliders className="w-4 h-4 text-teal-600" />
                Interactive Screening Threshold Tuner (Elevated Risk: Moderate + High)
              </h2>
              <p className="text-xs text-slate-500">
                Slide to inspect precision/recall trade-offs and live confusion matrix counts.
              </p>
            </div>
            <button
              type="button"
              onClick={() => setThreshold(optThreshold)}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg border border-slate-200 bg-slate-50 hover:bg-slate-100 text-slate-700 cursor-pointer"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              Reset to Optimal ({optThreshold.toFixed(2)})
            </button>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-center">
            <div className="lg:col-span-6 space-y-4">
              <div>
                <div className="flex justify-between text-xs font-medium text-slate-700 mb-1.5">
                  <span>Decision Threshold</span>
                  <span className="font-mono text-sm font-bold text-teal-700">
                    {activeSweep.threshold.toFixed(2)}
                  </span>
                </div>
                <input
                  type="range"
                  min={0.05}
                  max={0.95}
                  step={0.01}
                  value={threshold}
                  onChange={(e) => setThreshold(Number(e.target.value))}
                  className="w-full accent-teal-600 cursor-pointer"
                />
                <div className="flex justify-between text-[11px] text-slate-400 mt-1">
                  <span>0.05 (Max Sensitivity)</span>
                  <span>0.50</span>
                  <span>0.95 (Max Specificity)</span>
                </div>
              </div>

              <div className="grid grid-cols-4 gap-2 text-center">
                {[
                  { label: 'Precision', val: `${(activeSweep.precision * 100).toFixed(1)}%` },
                  { label: 'Recall', val: `${(activeSweep.recall * 100).toFixed(1)}%` },
                  { label: 'Specificity', val: `${(activeSweep.specificity * 100).toFixed(1)}%` },
                  { label: 'F2 Score', val: activeSweep.f2.toFixed(3) },
                ].map((m) => (
                  <div key={m.label} className="bg-slate-50 p-2.5 rounded-lg border border-slate-100">
                    <div className="text-[11px] text-slate-500">{m.label}</div>
                    <div className="text-sm font-bold font-mono text-slate-900 mt-0.5">{m.val}</div>
                  </div>
                ))}
              </div>
            </div>

            {/* 2x2 Confusion Matrix */}
            <div className="lg:col-span-6">
              <div className="grid grid-cols-2 gap-2.5 text-center">
                <div className="p-3.5 rounded-lg bg-emerald-50 border border-emerald-200">
                  <div className="text-[11px] font-semibold text-emerald-700 uppercase">True Positive (TP)</div>
                  <div className="text-2xl font-bold font-mono text-emerald-900 mt-1">
                    {activeSweep.tp.toLocaleString()}
                  </div>
                  <div className="text-[11px] text-emerald-700">Correctly flagged elevated</div>
                </div>
                <div className="p-3.5 rounded-lg bg-amber-50 border border-amber-200">
                  <div className="text-[11px] font-semibold text-amber-700 uppercase">False Positive (FP)</div>
                  <div className="text-2xl font-bold font-mono text-amber-900 mt-1">
                    {activeSweep.fp.toLocaleString()}
                  </div>
                  <div className="text-[11px] text-amber-700">Low-risk flagged for screening</div>
                </div>
                <div className="p-3.5 rounded-lg bg-rose-50 border border-rose-200">
                  <div className="text-[11px] font-semibold text-rose-700 uppercase">False Negative (FN)</div>
                  <div className="text-2xl font-bold font-mono text-rose-900 mt-1">
                    {activeSweep.fn.toLocaleString()}
                  </div>
                  <div className="text-[11px] text-rose-700">Missed elevated-risk case</div>
                </div>
                <div className="p-3.5 rounded-lg bg-sky-50 border border-sky-200">
                  <div className="text-[11px] font-semibold text-sky-700 uppercase">True Negative (TN)</div>
                  <div className="text-2xl font-bold font-mono text-sky-900 mt-1">
                    {activeSweep.tn.toLocaleString()}
                  </div>
                  <div className="text-[11px] text-sky-700">Correctly cleared Low risk</div>
                </div>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Charts Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* ROC Curve */}
        <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-xs">
          <h3 className="text-sm font-semibold text-slate-800 mb-3">
            ROC Curve (AUC = {hm.roc_auc.toFixed(4)})
          </h3>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart data={metrics.roc_curve} margin={{ top: 5, right: 16, bottom: 16, left: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis
                  dataKey="fpr"
                  type="number"
                  domain={[0, 1]}
                  tick={{ fontSize: 11 }}
                  label={{ value: 'False Positive Rate', position: 'insideBottom', offset: -8, fontSize: 11 }}
                />
                <YAxis
                  dataKey="tpr"
                  type="number"
                  domain={[0, 1]}
                  tick={{ fontSize: 11 }}
                  label={{ value: 'True Positive Rate', angle: -90, position: 'insideLeft', fontSize: 11 }}
                />
                <Tooltip formatter={(v) => Number(v).toFixed(4)} />
                <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke="#94a3b8" strokeDasharray="4 4" />
                <Area type="monotone" dataKey="tpr" stroke="#0d9488" fill="#ccfbf1" strokeWidth={2} dot={false} />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Precision-Recall Curve */}
        <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-xs">
          <h3 className="text-sm font-semibold text-slate-800 mb-3">
            Precision-Recall Curve (PR-AUC = {hm.pr_auc.toFixed(4)})
          </h3>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart data={metrics.pr_curve} margin={{ top: 5, right: 16, bottom: 16, left: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis
                  dataKey="recall"
                  type="number"
                  domain={[0, 1]}
                  tick={{ fontSize: 11 }}
                  label={{ value: 'Recall', position: 'insideBottom', offset: -8, fontSize: 11 }}
                />
                <YAxis
                  dataKey="precision"
                  type="number"
                  domain={[0, 1]}
                  tick={{ fontSize: 11 }}
                  label={{ value: 'Precision', angle: -90, position: 'insideLeft', fontSize: 11 }}
                />
                <Tooltip formatter={(v) => Number(v).toFixed(4)} />
                <ReferenceLine y={0.4} stroke="#94a3b8" strokeDasharray="4 4" />
                <Area type="monotone" dataKey="precision" stroke="#2563eb" fill="#dbeafe" strokeWidth={2} dot={false} />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Calibration Reliability Curve */}
        <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-xs">
          <h3 className="text-sm font-semibold text-slate-800 mb-3">
            Calibration Reliability Curve (ECE = {hm.ece.toFixed(4)})
          </h3>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={calibrationData} margin={{ top: 5, right: 16, bottom: 16, left: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis
                  dataKey="pred"
                  type="number"
                  domain={[0, 1]}
                  tick={{ fontSize: 11 }}
                  label={{ value: 'Mean Predicted Probability', position: 'insideBottom', offset: -8, fontSize: 11 }}
                />
                <YAxis
                  type="number"
                  domain={[0, 1]}
                  tick={{ fontSize: 11 }}
                  label={{ value: 'Observed Positive Rate', angle: -90, position: 'insideLeft', fontSize: 11 }}
                />
                <Tooltip formatter={(v) => Number(v).toFixed(4)} />
                <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke="#94a3b8" strokeDasharray="4 4" />
                <Line type="monotone" dataKey="actual" stroke="#0d9488" strokeWidth={2.5} dot={{ r: 4 }} name="Observed" />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Global SHAP Feature Importance */}
        <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-xs">
          <h3 className="text-sm font-semibold text-slate-800 mb-1">
            Global SHAP Feature Importance (Top 12)
          </h3>
          <p className="text-[11px] text-slate-400 mb-2">
            Rose = increases risk, Emerald = decreases risk, Slate = categorical
          </p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={shapChartData} layout="vertical" margin={{ top: 0, right: 20, bottom: 0, left: 40 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" horizontal={false} />
                <XAxis type="number" tick={{ fontSize: 11 }} />
                <YAxis type="category" dataKey="feature" width={135} tick={{ fontSize: 11 }} />
                <Tooltip formatter={(v) => Number(v).toFixed(4)} />
                <Bar dataKey="importance" radius={[0, 4, 4, 0]}>
                  {shapChartData.map((entry) => (
                    <Cell
                      key={entry.feature}
                      fill={
                        entry.direction === 'increases_risk'
                          ? '#e11d48'
                          : entry.direction === 'decreases_risk'
                            ? '#10b981'
                            : '#64748b'
                      }
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Candidate Model Leaderboard */}
      <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-xs space-y-3">
        <h2 className="text-sm font-semibold text-slate-800 flex items-center gap-1.5">
          <Award className="w-4 h-4 text-teal-600" />
          5-Fold Stratified CV Candidate Leaderboard (Click Headers to Sort)
        </h2>
        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left">
            <thead className="bg-slate-50 text-slate-600 uppercase">
              <tr>
                <th className="px-3 py-2">Model</th>
                {[
                  ['roc_auc_ovr_macro', 'ROC-AUC'],
                  ['pr_auc_macro', 'PR-AUC'],
                  ['recall_macro', 'Recall'],
                  ['precision_macro', 'Precision'],
                  ['f2_macro', 'F2'],
                  ['brier_score_multiclass', 'Brier'],
                ].map(([key, label]) => (
                  <th
                    key={key}
                    onClick={() => handleSort(key)}
                    className="px-3 py-2 cursor-pointer hover:text-teal-700 select-none"
                  >
                    {label} {sortKey === key ? (sortAsc ? '↑' : '↓') : ''}
                  </th>
                ))}
                <th className="px-3 py-2">CV Time</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {sortedLeaderboard.map((row) => {
                const isWinner = row.name === winnerName;
                return (
                  <tr key={row.name} className={isWinner ? 'bg-teal-50/60 font-medium' : 'hover:bg-slate-50'}>
                    <td className="px-3 py-2 font-mono">
                      {row.name}
                      {isWinner && (
                        <span className="ml-2 px-1.5 py-0.5 text-[10px] rounded bg-teal-600 text-white">
                          DEPLOYED
                        </span>
                      )}
                    </td>
                    <td className="px-3 py-2 font-mono">{row.metrics.roc_auc_ovr_macro.toFixed(4)}</td>
                    <td className="px-3 py-2 font-mono">{row.metrics.pr_auc_macro.toFixed(4)}</td>
                    <td className="px-3 py-2 font-mono">{row.metrics.recall_macro.toFixed(4)}</td>
                    <td className="px-3 py-2 font-mono">{row.metrics.precision_macro.toFixed(4)}</td>
                    <td className="px-3 py-2 font-mono">{row.metrics.f2_macro.toFixed(4)}</td>
                    <td className="px-3 py-2 font-mono">{row.metrics.brier_score_multiclass.toFixed(4)}</td>
                    <td className="px-3 py-2 font-mono text-slate-500">{row.cv_time_sec}s</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
