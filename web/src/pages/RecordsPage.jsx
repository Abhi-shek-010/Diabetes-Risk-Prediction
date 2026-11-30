import React, { useMemo, useState } from 'react';
import {
  ArrowUpRight,
  ChevronDown,
  ChevronUp,
  History,
  Search,
  Table2,
  Trash2,
} from 'lucide-react';
import { useArtifacts } from '../hooks/useArtifacts';
import {
  clearSessionRuns,
  deleteSessionRun,
  exportRunsAsCsv,
  exportRunsAsJson,
  loadSessionRuns,
} from '../utils/sessionStore';

const PAGE_SIZE = 20;

const OUTCOME_BADGE = {
  TP: 'bg-emerald-50 text-emerald-700 border-emerald-200',
  TN: 'bg-sky-50 text-sky-700 border-sky-200',
  FP: 'bg-amber-50 text-amber-700 border-amber-200',
  FN: 'bg-rose-50 text-rose-700 border-rose-200',
};

export default function RecordsPage({ onInspectInPredictor }) {
  const { data, loading, error } = useArtifacts(['test_records.json', 'feature_schema.json']);
  const records = data['test_records.json'] || [];

  const [tab, setTab] = useState('holdout');
  const [outcomeFilter, setOutcomeFilter] = useState('All');
  const [tierFilter, setTierFilter] = useState('All');
  const [search, setSearch] = useState('');
  const [sortField, setSortField] = useState('id');
  const [sortAsc, setSortAsc] = useState(true);
  const [page, setPage] = useState(1);
  const [expandedId, setExpandedId] = useState(null);

  const [sessionRuns, setSessionRuns] = useState(() => loadSessionRuns());

  const outcomeCounts = useMemo(() => {
    const counts = { All: records.length, TP: 0, TN: 0, FP: 0, FN: 0 };
    for (const r of records) {
      counts[r.outcome_type] = (counts[r.outcome_type] || 0) + 1;
    }
    return counts;
  }, [records]);

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return records
      .filter((r) => (outcomeFilter === 'All' ? true : r.outcome_type === outcomeFilter))
      .filter((r) => (tierFilter === 'All' ? true : r.risk_tier === tierFilter))
      .filter((r) => {
        if (!q) return true;
        return (
          String(r.id).includes(q) ||
          String(r.actual_label).toLowerCase().includes(q) ||
          String(r.features?.city || '').toLowerCase().includes(q) ||
          String(r.features?.gender || '').toLowerCase().includes(q)
        );
      })
      .sort((a, b) => {
        const av = a[sortField];
        const bv = b[sortField];
        if (typeof av === 'number' && typeof bv === 'number') {
          return sortAsc ? av - bv : bv - av;
        }
        return sortAsc
          ? String(av).localeCompare(String(bv))
          : String(bv).localeCompare(String(av));
      });
  }, [records, outcomeFilter, tierFilter, search, sortField, sortAsc]);

  const totalPages = Math.max(1, Math.ceil(filtered.length / PAGE_SIZE));
  const paged = filtered.slice((page - 1) * PAGE_SIZE, page * PAGE_SIZE);

  const handleSort = (field) => {
    if (sortField === field) setSortAsc(!sortAsc);
    else {
      setSortField(field);
      setSortAsc(true);
    }
  };

  if (loading) {
    return <div className="h-64 bg-white rounded-xl border border-slate-200 animate-pulse" />;
  }

  if (error) {
    return (
      <div className="bg-rose-50 border border-rose-200 text-rose-800 p-4 rounded-xl text-sm">
        Failed to load testing records: {error}
      </div>
    );
  }

  return (
    <div className="space-y-6">
      {/* Header & Tabs */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4 bg-white p-5 rounded-xl border border-slate-200 shadow-xs">
        <div>
          <h1 className="text-xl font-bold text-slate-900 flex items-center gap-2">
            <Table2 className="w-5 h-5 text-teal-600" />
            Testing Records & Session History
          </h1>
          <p className="text-sm text-slate-500 mt-0.5">
            Inspect stratified holdout predictions or review your local browser testing history.
          </p>
        </div>

        <div className="inline-flex rounded-lg bg-slate-100 p-1 self-start">
          <button
            type="button"
            onClick={() => setTab('holdout')}
            className={`px-3.5 py-1.5 text-sm font-medium rounded-md transition cursor-pointer ${
              tab === 'holdout' ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600'
            }`}
          >
            Holdout Set ({records.length})
          </button>
          <button
            type="button"
            onClick={() => setTab('session')}
            className={`px-3.5 py-1.5 text-sm font-medium rounded-md transition cursor-pointer ${
              tab === 'session' ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600'
            }`}
          >
            Session History ({sessionRuns.length})
          </button>
        </div>
      </div>

      {tab === 'holdout' ? (
        <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-xs space-y-4">
          {/* Outcome Pills & Filters */}
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap gap-2">
              {['All', 'TP', 'TN', 'FP', 'FN'].map((o) => (
                <button
                  key={o}
                  type="button"
                  onClick={() => {
                    setOutcomeFilter(o);
                    setPage(1);
                  }}
                  className={`px-3 py-1 rounded-full text-xs font-semibold border transition cursor-pointer ${
                    outcomeFilter === o
                      ? 'bg-teal-600 text-white border-teal-600'
                      : 'bg-slate-50 text-slate-700 border-slate-200 hover:bg-slate-100'
                  }`}
                >
                  {o} ({outcomeCounts[o] ?? 0})
                </button>
              ))}
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <div className="relative">
                <Search className="w-3.5 h-3.5 text-slate-400 absolute left-2.5 top-2" />
                <input
                  type="text"
                  value={search}
                  onChange={(e) => {
                    setSearch(e.target.value);
                    setPage(1);
                  }}
                  placeholder="Search ID, city, class..."
                  className="pl-8 pr-3 py-1.5 text-xs rounded-lg border border-slate-200 focus:outline-none focus:ring-2 focus:ring-teal-200"
                />
              </div>
              <select
                value={tierFilter}
                onChange={(e) => {
                  setTierFilter(e.target.value);
                  setPage(1);
                }}
                className="px-2.5 py-1.5 text-xs rounded-lg border border-slate-200 bg-white"
              >
                <option value="All">All Tiers</option>
                <option value="Low">Low Tier</option>
                <option value="Moderate">Moderate Tier</option>
                <option value="High">High Tier</option>
              </select>
            </div>
          </div>

          {/* Table */}
          <div className="overflow-x-auto border border-slate-200 rounded-lg">
            <table className="w-full text-xs text-left">
              <thead className="bg-slate-50 text-slate-600 uppercase">
                <tr>
                  <th onClick={() => handleSort('id')} className="px-3 py-2 cursor-pointer">
                    ID {sortField === 'id' ? (sortAsc ? '↑' : '↓') : ''}
                  </th>
                  <th className="px-3 py-2">Age / FBS / HbA1c / BMI</th>
                  <th onClick={() => handleSort('actual_label')} className="px-3 py-2 cursor-pointer">
                    Actual
                  </th>
                  <th onClick={() => handleSort('predicted_prob')} className="px-3 py-2 cursor-pointer">
                    Elevated Prob {sortField === 'predicted_prob' ? (sortAsc ? '↑' : '↓') : ''}
                  </th>
                  <th onClick={() => handleSort('risk_tier')} className="px-3 py-2 cursor-pointer">
                    Tier
                  </th>
                  <th onClick={() => handleSort('outcome_type')} className="px-3 py-2 cursor-pointer">
                    Outcome
                  </th>
                  <th className="px-3 py-2 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {paged.map((rec) => {
                  const isExpanded = expandedId === rec.id;
                  return (
                    <React.Fragment key={rec.id}>
                      <tr className="hover:bg-slate-50">
                        <td className="px-3 py-2 font-mono font-medium">#{rec.id}</td>
                        <td className="px-3 py-2 font-mono text-slate-600">
                          {rec.features.age}y / {rec.features.fasting_blood_sugar} / {rec.features.hba1c_level}% /{' '}
                          {rec.features.bmi}
                        </td>
                        <td className="px-3 py-2 font-medium">{rec.actual_label}</td>
                        <td className="px-3 py-2 font-mono">{(rec.predicted_prob * 100).toFixed(1)}%</td>
                        <td className="px-3 py-2 font-semibold">{rec.risk_tier}</td>
                        <td className="px-3 py-2">
                          <span
                            className={`px-2 py-0.5 rounded-full text-[11px] font-semibold border ${
                              OUTCOME_BADGE[rec.outcome_type] || ''
                            }`}
                          >
                            {rec.outcome_type}
                          </span>
                        </td>
                        <td className="px-3 py-2 text-right space-x-2 whitespace-nowrap">
                          <button
                            type="button"
                            onClick={() => setExpandedId(isExpanded ? null : rec.id)}
                            className="inline-flex items-center gap-1 text-slate-600 hover:text-slate-900 cursor-pointer"
                          >
                            {isExpanded ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
                            Details
                          </button>
                          <button
                            type="button"
                            onClick={() => onInspectInPredictor(rec.features)}
                            className="inline-flex items-center gap-1 text-teal-700 hover:text-teal-900 font-semibold cursor-pointer"
                          >
                            Inspect in Predictor
                            <ArrowUpRight className="w-3.5 h-3.5" />
                          </button>
                        </td>
                      </tr>
                      {isExpanded && (
                        <tr className="bg-slate-50/70">
                          <td colSpan={7} className="px-4 py-3">
                            <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-6 gap-2 text-[11px]">
                              {Object.entries(rec.features).map(([k, v]) => (
                                <div key={k} className="bg-white p-2 rounded border border-slate-200">
                                  <div className="text-slate-400 truncate">{k}</div>
                                  <div className="font-mono font-medium text-slate-800">
                                    {v === '' || v === null ? '(missing)' : String(v)}
                                  </div>
                                </div>
                              ))}
                            </div>
                          </td>
                        </tr>
                      )}
                    </React.Fragment>
                  );
                })}
              </tbody>
            </table>
          </div>

          {/* Pagination */}
          <div className="flex items-center justify-between text-xs text-slate-500">
            <span>
              Showing {paged.length} of {filtered.length} matching records (Page {page} / {totalPages})
            </span>
            <div className="flex gap-2">
              <button
                type="button"
                disabled={page <= 1}
                onClick={() => setPage((p) => Math.max(1, p - 1))}
                className="px-3 py-1 rounded border border-slate-200 disabled:opacity-40 cursor-pointer"
              >
                Prev
              </button>
              <button
                type="button"
                disabled={page >= totalPages}
                onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
                className="px-3 py-1 rounded border border-slate-200 disabled:opacity-40 cursor-pointer"
              >
                Next
              </button>
            </div>
          </div>
        </div>
      ) : (
        /* Session History Tab */
        <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-xs space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-sm font-semibold text-slate-800 flex items-center gap-1.5">
              <History className="w-4 h-4 text-teal-600" />
              Saved Browser Predictions ({sessionRuns.length})
            </h2>
            {sessionRuns.length > 0 && (
              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={() => exportRunsAsCsv(sessionRuns)}
                  className="px-3 py-1.5 text-xs rounded-lg border border-slate-200 hover:bg-slate-50 cursor-pointer"
                >
                  Export CSV
                </button>
                <button
                  type="button"
                  onClick={() => exportRunsAsJson(sessionRuns)}
                  className="px-3 py-1.5 text-xs rounded-lg border border-slate-200 hover:bg-slate-50 cursor-pointer"
                >
                  Export JSON
                </button>
                <button
                  type="button"
                  onClick={() => setSessionRuns(clearSessionRuns())}
                  className="px-3 py-1.5 text-xs rounded-lg border border-rose-200 text-rose-600 hover:bg-rose-50 cursor-pointer"
                >
                  Clear All History
                </button>
              </div>
            )}
          </div>

          {sessionRuns.length === 0 ? (
            <div className="py-10 text-center text-sm text-slate-400">
              No predictions saved yet. Run an assessment on the Test New Data tab to populate history.
            </div>
          ) : (
            <div className="overflow-x-auto border border-slate-200 rounded-lg">
              <table className="w-full text-xs text-left">
                <thead className="bg-slate-50 text-slate-600 uppercase">
                  <tr>
                    <th className="px-3 py-2">Timestamp</th>
                    <th className="px-3 py-2">FBS / HbA1c / BMI</th>
                    <th className="px-3 py-2">Elevated Prob</th>
                    <th className="px-3 py-2">Risk Tier</th>
                    <th className="px-3 py-2">Latency</th>
                    <th className="px-3 py-2 text-right">Actions</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {sessionRuns.map((run) => (
                    <tr key={run.id} className="hover:bg-slate-50">
                      <td className="px-3 py-2 text-slate-500">
                        {new Date(run.timestamp).toLocaleString()}
                      </td>
                      <td className="px-3 py-2 font-mono">
                        {run.input?.fasting_blood_sugar ?? '—'} / {run.input?.hba1c_level ?? '—'} /{' '}
                        {run.input?.bmi ?? '—'}
                      </td>
                      <td className="px-3 py-2 font-mono">{(run.probability * 100).toFixed(1)}%</td>
                      <td className="px-3 py-2 font-semibold">{run.riskTier}</td>
                      <td className="px-3 py-2 font-mono text-slate-500">{run.latencyMs} ms</td>
                      <td className="px-3 py-2 text-right space-x-3">
                        <button
                          type="button"
                          onClick={() => onInspectInPredictor(run.input)}
                          className="text-teal-700 hover:text-teal-900 font-semibold cursor-pointer"
                        >
                          Re-run in Predictor
                        </button>
                        <button
                          type="button"
                          onClick={() => setSessionRuns(deleteSessionRun(run.id))}
                          className="text-slate-400 hover:text-rose-600 cursor-pointer"
                          title="Delete row"
                        >
                          <Trash2 className="w-3.5 h-3.5 inline" />
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
