import React, { useMemo, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Database } from 'lucide-react';
import { useArtifacts } from '../hooks/useArtifacts';

export default function DataInsightsPage() {
  const { data, loading, error } = useArtifacts(['eda_summary.json']);
  const eda = data['eda_summary.json'];

  const numericNames = useMemo(
    () => (eda?.numeric_features ? Object.keys(eda.numeric_features) : []),
    [eda],
  );
  const [selectedFeature, setSelectedFeature] = useState('fasting_blood_sugar');

  const activeFeature = numericNames.includes(selectedFeature)
    ? selectedFeature
    : numericNames[0] || '';

  const histogramData = useMemo(() => {
    if (!eda || !activeFeature) return [];
    const feat = eda.numeric_features[activeFeature];
    const edges = feat?.histogram?.bin_edges || [];
    const byClass = feat?.histogram?.counts_by_class || {};
    const rows = [];
    for (let i = 0; i < edges.length - 1; i += 1) {
      rows.push({
        bin: `${edges[i].toFixed(1)}–${edges[i + 1].toFixed(1)}`,
        Low: byClass.Low?.[i] ?? 0,
        Moderate: byClass.Moderate?.[i] ?? 0,
        High: byClass.High?.[i] ?? 0,
      });
    }
    return rows;
  }, [eda, activeFeature]);

  const classBalanceData = useMemo(() => {
    if (!eda?.target) return [];
    return eda.target.classes.map((cls) => ({
      className: cls,
      count: eda.target.class_counts[cls] ?? 0,
      pct: eda.target.class_percentages[cls] ?? 0,
    }));
  }, [eda]);

  if (loading) {
    return <div className="h-64 bg-white rounded-xl border border-slate-200 animate-pulse" />;
  }

  if (error) {
    return (
      <div className="bg-rose-50 border border-rose-200 text-rose-800 p-4 rounded-xl text-sm">
        Failed to load EDA summary: {error}
      </div>
    );
  }

  const ds = eda.dataset;
  const anom = eda.anomalies;
  const totalMissing = Object.values(anom.missing_summary || {}).reduce((acc, v) => acc + v.count, 0);
  const totalZeroHits = Object.values(anom.zero_as_missing_counts || {}).reduce((a, b) => a + b, 0);
  const featStats = activeFeature ? eda.numeric_features[activeFeature] : null;

  return (
    <div className="space-y-6">
      <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-xs">
        <h1 className="text-xl font-bold text-slate-900 flex items-center gap-2">
          <Database className="w-5 h-5 text-teal-600" />
          Dataset Explorer & Health Profile
        </h1>
        <p className="text-sm text-slate-500 mt-0.5">
          Automated profiling of <code className="text-xs bg-slate-100 px-1.5 py-0.5 rounded">data/raw/diabetes_risk.csv</code>.
        </p>
      </div>

      {/* Summary Cards */}
      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
        {[
          { label: 'Total Rows', value: ds.rows.toLocaleString() },
          { label: 'Features', value: `${ds.numeric_feature_count} num / ${ds.categorical_feature_count} cat` },
          { label: 'Exact Duplicates', value: ds.duplicate_count },
          { label: 'Missing Cells', value: totalMissing.toLocaleString() },
          { label: 'Zero-as-Missing', value: totalZeroHits },
          { label: 'BP Anomalies', value: anom.diastolic_ge_systolic_count },
        ].map((card) => (
          <div key={card.label} className="bg-white p-4 rounded-xl border border-slate-200 shadow-xs">
            <div className="text-xs text-slate-500">{card.label}</div>
            <div className="text-xl font-bold font-mono text-slate-900 mt-1">{card.value}</div>
          </div>
        ))}
      </div>

      {/* Class Balance & Correlations */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-xs">
          <h2 className="text-sm font-semibold text-slate-800 mb-3">Target Class Balance</h2>
          <div className="h-60">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={classBalanceData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                <XAxis dataKey="className" tick={{ fontSize: 12 }} />
                <YAxis tick={{ fontSize: 11 }} />
                <Tooltip formatter={(v) => Number(v).toLocaleString()} />
                <Bar dataKey="count" radius={[6, 6, 0, 0]}>
                  {classBalanceData.map((c) => (
                    <Cell
                      key={c.className}
                      fill={
                        c.className === 'Low' ? '#10b981' : c.className === 'Moderate' ? '#f59e0b' : '#ef4444'
                      }
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-xs">
          <h2 className="text-sm font-semibold text-slate-800 mb-3">
            Target Correlations (Pearson r with Ordinal Risk)
          </h2>
          <div className="h-60">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={eda.top_target_correlations}
                layout="vertical"
                margin={{ top: 0, right: 20, bottom: 0, left: 40 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" horizontal={false} />
                <XAxis type="number" domain={[-0.2, 0.85]} tick={{ fontSize: 11 }} />
                <YAxis type="category" dataKey="feature" width={140} tick={{ fontSize: 11 }} />
                <Tooltip formatter={(v) => Number(v).toFixed(4)} />
                <Bar dataKey="pearson_r" radius={[0, 4, 4, 0]}>
                  {eda.top_target_correlations.map((c) => (
                    <Cell key={c.feature} fill={c.pearson_r >= 0 ? '#0d9488' : '#e11d48'} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Feature Distribution Selector */}
      <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-xs space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-sm font-semibold text-slate-800">
              Feature Distribution by Risk Class
            </h2>
            {featStats && (
              <p className="text-xs text-slate-500 mt-0.5 font-mono">
                min={featStats.min} | median={featStats.median} | mean={featStats.mean} | max={featStats.max} | std={featStats.std}
              </p>
            )}
          </div>
          <select
            value={activeFeature}
            onChange={(e) => setSelectedFeature(e.target.value)}
            className="px-3 py-1.5 text-sm rounded-lg border border-slate-200 bg-white font-medium"
          >
            {numericNames.map((name) => (
              <option key={name} value={name}>
                {name}
              </option>
            ))}
          </select>
        </div>

        <div className="h-72">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={histogramData} margin={{ top: 5, right: 16, bottom: 24, left: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
              <XAxis dataKey="bin" tick={{ fontSize: 10 }} angle={-25} textAnchor="end" interval={1} />
              <YAxis tick={{ fontSize: 11 }} />
              <Tooltip />
              <Legend verticalAlign="top" height={30} />
              <Bar dataKey="Low" fill="#10b981" />
              <Bar dataKey="Moderate" fill="#f59e0b" />
              <Bar dataKey="High" fill="#ef4444" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
}
