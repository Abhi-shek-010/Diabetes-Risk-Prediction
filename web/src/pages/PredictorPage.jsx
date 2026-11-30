import React, { useEffect, useMemo, useState } from 'react';
import Papa from 'papaparse';
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Download,
  FileSpreadsheet,
  History,
  Play,
  ShieldCheck,
  Trash2,
  Upload,
} from 'lucide-react';
import RiskGauge from '../components/RiskGauge';
import { loadSchema, predictBatch, predictSingle } from '../inference/onnxPredictor';
import {
  addSessionRun,
  clearSessionRuns,
  deleteSessionRun,
  exportRunsAsCsv,
  exportRunsAsJson,
  loadSessionRuns,
  triggerDownload,
} from '../utils/sessionStore';

function buildInitialForm(schema) {
  const initial = {};
  for (const f of schema.features) {
    if (f.type === 'numeric') {
      initial[f.name] = f.median ?? '';
    } else {
      initial[f.name] = f.default ?? f.options?.[0] ?? '';
    }
  }
  return initial;
}

export default function PredictorPage({ prefillRecord, onClearPrefill }) {
  const [mode, setMode] = useState('single');
  const [schema, setSchema] = useState(null);
  const [shapSummary, setShapSummary] = useState(null);
  const [formValues, setFormValues] = useState({});
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [toast, setToast] = useState('');

  // Batch state
  const [batchRows, setBatchRows] = useState([]);
  const [batchResults, setBatchResults] = useState([]);
  const [batchFileName, setBatchFileName] = useState('');

  // Session history
  const [sessionRuns, setSessionRuns] = useState(() => loadSessionRuns());

  useEffect(() => {
    const base = import.meta.env.BASE_URL || '/';
    const normBase = base.endsWith('/') ? base : `${base}/`;
    Promise.all([
      loadSchema(),
      fetch(`${normBase}artifacts/shap_summary.json`).then((r) => (r.ok ? r.json() : null)),
    ])
      .then(([s, shap]) => {
        setSchema(s);
        setShapSummary(shap);
        setFormValues(prefillRecord ? { ...buildInitialForm(s), ...prefillRecord } : buildInitialForm(s));
      })
      .catch((err) => setError(err.message || 'Failed to load schema'));
  }, []);

  useEffect(() => {
    if (prefillRecord && schema) {
      setMode('single');
      setFormValues({ ...buildInitialForm(schema), ...prefillRecord });
      setResult(null);
      setError('');
      if (onClearPrefill) onClearPrefill();
    }
  }, [prefillRecord, schema, onClearPrefill]);

  const shapLookup = useMemo(() => {
    const map = {};
    if (shapSummary?.global_importance) {
      for (const item of shapSummary.global_importance) {
        map[item.feature] = item;
      }
    }
    return map;
  }, [shapSummary]);

  const fieldWarnings = useMemo(() => {
    if (!schema) return {};
    const warnings = {};
    for (const f of schema.features) {
      if (f.type !== 'numeric') continue;
      const raw = formValues[f.name];
      if (raw === '' || raw === null || raw === undefined) continue;
      const num = Number(raw);
      if (Number.isNaN(num)) {
        warnings[f.name] = 'Invalid number';
      } else if (f.zero_invalid && num === 0) {
        warnings[f.name] = 'Zero is biologically invalid (treated as missing / imputed)';
      } else if (num < f.min || num > f.max) {
        warnings[f.name] = `Outside observed range [${f.min}, ${f.max}]`;
      }
    }
    const sys = Number(formValues.blood_pressure_systolic);
    const dia = Number(formValues.blood_pressure_diastolic);
    if (!Number.isNaN(sys) && !Number.isNaN(dia) && sys > 0 && dia >= sys) {
      warnings.blood_pressure_diastolic = 'Diastolic BP should be lower than Systolic BP';
    }
    return warnings;
  }, [schema, formValues]);

  const showToast = (msg) => {
    setToast(msg);
    window.setTimeout(() => setToast(''), 3000);
  };

  const handleFieldChange = (name, value) => {
    setFormValues((prev) => ({ ...prev, [name]: value }));
  };

  const applyPreset = (preset) => {
    setFormValues({ ...preset.values });
    setResult(null);
    setError('');
  };

  const handlePredictSingle = async (e) => {
    e.preventDefault();
    setLoading(true);
    setError('');
    try {
      const pred = await predictSingle(formValues);
      setResult(pred);
      const next = addSessionRun({
        mode: 'single',
        input: { ...formValues },
        ...pred,
      });
      setSessionRuns(next);
      showToast('Prediction saved to local browser session history.');
    } catch (err) {
      setError(err.message || 'ONNX inference failed');
    } finally {
      setLoading(false);
    }
  };

  const handleDownloadTemplate = () => {
    if (!schema) return;
    const sample = {};
    for (const f of schema.features) {
      sample[f.name] = f.type === 'numeric' ? f.median : f.default ?? f.options?.[0] ?? '';
    }
    const csv = Papa.unparse([sample]);
    triggerDownload(new Blob([csv], { type: 'text/csv;charset=utf-8;' }), 'diabetes_risk_template.csv');
  };

  const handleCsvUpload = (file) => {
    if (!file || !schema) return;
    setError('');
    setBatchFileName(file.name);
    Papa.parse(file, {
      header: true,
      skipEmptyLines: true,
      complete: async (parsed) => {
        const rows = parsed.data || [];
        if (rows.length === 0) {
          setError('Uploaded CSV has no data rows.');
          return;
        }
        const cols = parsed.meta?.fields || Object.keys(rows[0]);
        const missing = schema.features.map((f) => f.name).filter((n) => !cols.includes(n));
        if (missing.length > 0) {
          setError(`CSV is missing required columns: ${missing.join(', ')}`);
          return;
        }
        setLoading(true);
        try {
          const preds = await predictBatch(rows);
          const merged = rows.map((row, idx) => ({
            rowNum: idx + 1,
            input: row,
            ...preds[idx],
          }));
          setBatchRows(rows);
          setBatchResults(merged);
          showToast(`Scored ${merged.length} rows locally in browser.`);
        } catch (err) {
          setError(err.message || 'Batch inference failed');
        } finally {
          setLoading(false);
        }
      },
      error: (err) => setError(`CSV parse error: ${err.message}`),
    });
  };

  const handleDownloadBatchCsv = () => {
    if (batchResults.length === 0) return;
    const out = batchResults.map((r) => ({
      ...r.input,
      predicted_elevated_prob: r.probability,
      prob_low: r.classProbs?.Low,
      prob_moderate: r.classProbs?.Moderate,
      prob_high: r.classProbs?.High,
      predicted_label: r.predictedLabel,
      risk_tier: r.riskTier,
    }));
    const csv = Papa.unparse(out);
    triggerDownload(new Blob([csv], { type: 'text/csv;charset=utf-8;' }), 'scored_diabetes_risk.csv');
  };

  const deviationItems = useMemo(() => {
    if (!schema || !result) return [];
    return schema.features
      .filter((f) => f.type === 'numeric')
      .map((f) => {
        const val = Number(formValues[f.name]);
        const isMissing = formValues[f.name] === '' || Number.isNaN(val) || (f.zero_invalid && val === 0);
        const z = !isMissing && f.std > 0 ? (val - f.median) / f.std : 0;
        const shapInfo = shapLookup[f.name];
        return {
          name: f.name,
          label: f.label,
          unit: f.unit,
          entered: isMissing ? 'Imputed' : val,
          median: f.median,
          zScore: z,
          importance: shapInfo?.normalized_importance ?? 0,
          direction: shapInfo?.direction ?? 'neutral',
        };
      })
      .sort((a, b) => b.importance - a.importance)
      .slice(0, 6);
  }, [schema, result, formValues, shapLookup]);

  const batchSummary = useMemo(() => {
    const counts = { Low: 0, Moderate: 0, High: 0 };
    for (const r of batchResults) {
      counts[r.riskTier] = (counts[r.riskTier] || 0) + 1;
    }
    return counts;
  }, [batchResults]);

  if (!schema) {
    return (
      <div className="p-8 text-center text-slate-500">
        {error ? (
          <div className="text-rose-600 font-medium">{error}</div>
        ) : (
          'Loading clinical feature schema & ONNX Runtime...'
        )}
      </div>
    );
  }

  return (
    <div className="space-y-6">
      {/* Header & Mode Switcher */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4 bg-white p-5 rounded-xl border border-slate-200 shadow-xs">
        <div>
          <h1 className="text-xl font-bold text-slate-900 flex items-center gap-2">
            <Activity className="w-5 h-5 text-teal-600" />
            Test New Data (Client-Side ONNX Inference)
          </h1>
          <p className="text-sm text-slate-500 mt-0.5 flex items-center gap-1.5">
            <ShieldCheck className="w-4 h-4 text-emerald-600" />
            Computed locally in your browser via WebAssembly — zero patient data leaves your device.
          </p>
        </div>

        <div className="inline-flex rounded-lg bg-slate-100 p-1 self-start">
          <button
            type="button"
            onClick={() => setMode('single')}
            className={`px-3.5 py-1.5 text-sm font-medium rounded-md transition ${
              mode === 'single' ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            Single Patient
          </button>
          <button
            type="button"
            onClick={() => setMode('batch')}
            className={`px-3.5 py-1.5 text-sm font-medium rounded-md transition ${
              mode === 'batch' ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            Batch CSV
          </button>
        </div>
      </div>

      {toast && (
        <div className="flex items-center gap-2 bg-emerald-50 border border-emerald-200 text-emerald-800 px-4 py-2.5 rounded-lg text-sm">
          <CheckCircle2 className="w-4 h-4 shrink-0" />
          <span>{toast}</span>
        </div>
      )}

      {error && (
        <div className="flex items-center gap-2 bg-rose-50 border border-rose-200 text-rose-800 px-4 py-2.5 rounded-lg text-sm">
          <AlertTriangle className="w-4 h-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {mode === 'single' ? (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          {/* Form Column */}
          <form
            onSubmit={handlePredictSingle}
            className="lg:col-span-7 bg-white p-5 rounded-xl border border-slate-200 shadow-xs space-y-5"
          >
            <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-slate-100">
              <span className="text-sm font-semibold text-slate-700">Quick Presets:</span>
              <div className="flex flex-wrap gap-2">
                {schema.presets.map((p) => (
                  <button
                    key={p.id}
                    type="button"
                    onClick={() => applyPreset(p)}
                    className="px-2.5 py-1 text-xs font-medium rounded-md border border-slate-200 bg-slate-50 hover:bg-slate-100 text-slate-700 transition"
                  >
                    {p.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              {schema.features.map((f) => {
                const warn = fieldWarnings[f.name];
                return (
                  <div key={f.name} className="space-y-1">
                    <label className="flex items-center justify-between text-xs font-medium text-slate-700">
                      <span>
                        {f.label}
                        {f.unit ? <span className="text-slate-400 ml-1">({f.unit})</span> : null}
                      </span>
                      {f.type === 'numeric' && (
                        <span className="text-[11px] text-slate-400">
                          med {f.median} [{f.min}–{f.max}]
                        </span>
                      )}
                    </label>

                    {f.type === 'numeric' ? (
                      <input
                        type="number"
                        step={f.step || 'any'}
                        value={formValues[f.name] ?? ''}
                        onChange={(e) => handleFieldChange(f.name, e.target.value)}
                        placeholder={`Median: ${f.median}`}
                        className={`w-full px-3 py-1.5 text-sm rounded-lg border bg-white focus:outline-none focus:ring-2 ${
                          warn
                            ? 'border-amber-400 focus:ring-amber-200'
                            : 'border-slate-200 focus:ring-teal-200 focus:border-teal-500'
                        }`}
                      />
                    ) : (
                      <select
                        value={formValues[f.name] ?? ''}
                        onChange={(e) => handleFieldChange(f.name, e.target.value)}
                        className="w-full px-3 py-1.5 text-sm rounded-lg border border-slate-200 bg-white focus:outline-none focus:ring-2 focus:ring-teal-200 focus:border-teal-500"
                      >
                        <option value="">(Missing / Unknown)</option>
                        {(f.options || []).map((opt) => (
                          <option key={opt} value={opt}>
                            {opt}
                          </option>
                        ))}
                      </select>
                    )}

                    {warn && (
                      <p className="text-[11px] text-amber-600 flex items-center gap-1">
                        <AlertTriangle className="w-3 h-3 shrink-0" />
                        {warn}
                      </p>
                    )}
                  </div>
                );
              })}
            </div>

            <div className="pt-2 flex justify-end">
              <button
                type="submit"
                disabled={loading}
                className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg bg-teal-600 hover:bg-teal-700 text-white text-sm font-semibold shadow-xs disabled:opacity-60 transition cursor-pointer"
              >
                <Play className="w-4 h-4" />
                {loading ? 'Running WASM Inference...' : 'Run Risk Assessment'}
              </button>
            </div>
          </form>

          {/* Result Column */}
          <div className="lg:col-span-5 space-y-5">
            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-xs">
              <h2 className="text-sm font-semibold text-slate-700 mb-4">Prediction Result</h2>
              {result ? (
                <div className="space-y-4">
                  <RiskGauge
                    probability={result.probability}
                    riskTier={result.riskTier}
                    classProbs={result.classProbs}
                  />
                  <div className="pt-3 border-t border-slate-100 flex items-center justify-between text-xs text-slate-500">
                    <span>Inference Latency (WASM)</span>
                    <span className="font-mono font-semibold text-slate-700">{result.latencyMs} ms</span>
                  </div>
                </div>
              ) : (
                <div className="py-12 text-center text-sm text-slate-400">
                  Select a preset or enter patient measurements, then click{' '}
                  <span className="font-medium text-slate-600">Run Risk Assessment</span>.
                </div>
              )}
            </div>

            {result && (
              <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-xs">
                <h2 className="text-sm font-semibold text-slate-700 mb-3">
                  Feature Deviation vs. Dataset Median (Top SHAP Drivers)
                </h2>
                <div className="space-y-2.5">
                  {deviationItems.map((item) => (
                    <div key={item.name} className="text-xs border-b border-slate-100 pb-2 last:border-0 last:pb-0">
                      <div className="flex justify-between font-medium text-slate-700">
                        <span>{item.label}</span>
                        <span className="font-mono">
                          {item.entered} {item.unit || ''}{' '}
                          <span className="text-slate-400 font-normal">(med {item.median})</span>
                        </span>
                      </div>
                      <div className="flex justify-between text-[11px] text-slate-500 mt-0.5">
                        <span>SHAP Share: {(item.importance * 100).toFixed(1)}%</span>
                        <span
                          className={
                            item.zScore > 0.5
                              ? 'text-rose-600 font-medium'
                              : item.zScore < -0.5
                                ? 'text-emerald-600 font-medium'
                                : 'text-slate-500'
                          }
                        >
                          {item.zScore >= 0 ? `+${item.zScore.toFixed(2)} SD` : `${item.zScore.toFixed(2)} SD`}
                        </span>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>
      ) : (
        /* Batch CSV Mode */
        <div className="bg-white p-6 rounded-xl border border-slate-200 shadow-xs space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-base font-semibold text-slate-800">Batch CSV Scoring</h2>
              <p className="text-xs text-slate-500">
                Upload a CSV matching the schema columns. All rows are scored locally in-browser.
              </p>
            </div>
            <button
              type="button"
              onClick={handleDownloadTemplate}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg border border-slate-200 bg-slate-50 hover:bg-slate-100 text-slate-700"
            >
              <Download className="w-3.5 h-3.5" />
              Download Template CSV
            </button>
          </div>

          <label className="flex flex-col items-center justify-center border-2 border-dashed border-slate-300 rounded-xl p-8 cursor-pointer hover:border-teal-500 hover:bg-teal-50/30 transition">
            <Upload className="w-7 h-7 text-slate-400 mb-2" />
            <span className="text-sm font-medium text-slate-700">
              {batchFileName ? `Loaded: ${batchFileName}` : 'Click to select a CSV file'}
            </span>
            <span className="text-xs text-slate-400 mt-1">Parsed locally via PapaParse + ONNX WASM</span>
            <input
              type="file"
              accept=".csv"
              className="hidden"
              onChange={(e) => handleCsvUpload(e.target.files?.[0])}
            />
          </label>

          {batchResults.length > 0 && (
            <div className="space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex flex-wrap gap-2 text-xs">
                  <span className="px-2.5 py-1 rounded-md bg-slate-100 font-medium">
                    Total: {batchRows.length}
                  </span>
                  <span className="px-2.5 py-1 rounded-md bg-emerald-50 text-emerald-700 font-medium">
                    Low: {batchSummary.Low}
                  </span>
                  <span className="px-2.5 py-1 rounded-md bg-amber-50 text-amber-700 font-medium">
                    Moderate: {batchSummary.Moderate}
                  </span>
                  <span className="px-2.5 py-1 rounded-md bg-rose-50 text-rose-700 font-medium">
                    High: {batchSummary.High}
                  </span>
                </div>
                <button
                  type="button"
                  onClick={handleDownloadBatchCsv}
                  className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg bg-teal-600 hover:bg-teal-700 text-white text-xs font-semibold"
                >
                  <FileSpreadsheet className="w-3.5 h-3.5" />
                  Download Scored CSV
                </button>
              </div>

              <div className="overflow-x-auto border border-slate-200 rounded-lg">
                <table className="w-full text-xs text-left">
                  <thead className="bg-slate-50 text-slate-600 uppercase">
                    <tr>
                      <th className="px-3 py-2">#</th>
                      <th className="px-3 py-2">Age</th>
                      <th className="px-3 py-2">FBS</th>
                      <th className="px-3 py-2">HbA1c</th>
                      <th className="px-3 py-2">Elevated Prob</th>
                      <th className="px-3 py-2">Risk Tier</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {batchResults.slice(0, 20).map((r) => (
                      <tr key={r.rowNum} className="hover:bg-slate-50">
                        <td className="px-3 py-2 font-mono">{r.rowNum}</td>
                        <td className="px-3 py-2">{r.input.age}</td>
                        <td className="px-3 py-2">{r.input.fasting_blood_sugar}</td>
                        <td className="px-3 py-2">{r.input.hba1c_level}</td>
                        <td className="px-3 py-2 font-mono">{(r.probability * 100).toFixed(1)}%</td>
                        <td className="px-3 py-2 font-semibold">{r.riskTier}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}

      {/* Session History */}
      <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-xs space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-sm font-semibold text-slate-700 flex items-center gap-1.5">
            <History className="w-4 h-4 text-slate-500" />
            Local Session History ({sessionRuns.length})
          </h2>
          {sessionRuns.length > 0 && (
            <div className="flex flex-wrap gap-2">
              <button
                type="button"
                onClick={() => exportRunsAsCsv(sessionRuns)}
                className="px-2.5 py-1 text-xs rounded-md border border-slate-200 hover:bg-slate-50"
              >
                Export CSV
              </button>
              <button
                type="button"
                onClick={() => exportRunsAsJson(sessionRuns)}
                className="px-2.5 py-1 text-xs rounded-md border border-slate-200 hover:bg-slate-50"
              >
                Export JSON
              </button>
              <button
                type="button"
                onClick={() => setSessionRuns(clearSessionRuns())}
                className="px-2.5 py-1 text-xs rounded-md border border-rose-200 text-rose-600 hover:bg-rose-50"
              >
                Clear All
              </button>
            </div>
          )}
        </div>

        {sessionRuns.length === 0 ? (
          <p className="text-xs text-slate-400">No assessments saved in this browser yet.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left">
              <thead className="bg-slate-50 text-slate-500">
                <tr>
                  <th className="px-3 py-2">Time</th>
                  <th className="px-3 py-2">FBS / HbA1c / BMI</th>
                  <th className="px-3 py-2">Elevated Prob</th>
                  <th className="px-3 py-2">Tier</th>
                  <th className="px-3 py-2">Latency</th>
                  <th className="px-3 py-2"></th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {sessionRuns.slice(0, 10).map((run) => (
                  <tr key={run.id}>
                    <td className="px-3 py-2 text-slate-500">
                      {new Date(run.timestamp).toLocaleTimeString()}
                    </td>
                    <td className="px-3 py-2 font-mono">
                      {run.input?.fasting_blood_sugar ?? '—'} / {run.input?.hba1c_level ?? '—'} /{' '}
                      {run.input?.bmi ?? '—'}
                    </td>
                    <td className="px-3 py-2 font-mono">{(run.probability * 100).toFixed(1)}%</td>
                    <td className="px-3 py-2 font-semibold">{run.riskTier}</td>
                    <td className="px-3 py-2 font-mono text-slate-500">{run.latencyMs} ms</td>
                    <td className="px-3 py-2 text-right">
                      <button
                        type="button"
                        onClick={() => setSessionRuns(deleteSessionRun(run.id))}
                        className="text-slate-400 hover:text-rose-600"
                        title="Delete run"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
