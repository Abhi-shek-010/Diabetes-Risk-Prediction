import Papa from 'papaparse';

const STORAGE_KEY = 'diabetes_risk_session_runs_v1';
const MAX_STORED_RUNS = 100;

export function loadSessionRuns() {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

export function addSessionRun(entry) {
  const runs = loadSessionRuns();
  const record = {
    id: crypto.randomUUID ? crypto.randomUUID() : `${Date.now()}-${Math.random().toString(16).slice(2)}`,
    timestamp: new Date().toISOString(),
    ...entry,
  };
  const next = [record, ...runs].slice(0, MAX_STORED_RUNS);
  window.localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
  return next;
}

export function deleteSessionRun(id) {
  const next = loadSessionRuns().filter((r) => r.id !== id);
  window.localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
  return next;
}

export function clearSessionRuns() {
  window.localStorage.removeItem(STORAGE_KEY);
  return [];
}

export function exportRunsAsJson(runs) {
  const blob = new Blob([JSON.stringify(runs, null, 2)], { type: 'application/json' });
  triggerDownload(blob, 'diabetes_risk_session_runs.json');
}

export function exportRunsAsCsv(runs) {
  const flat = runs.map((r) => ({
    id: r.id,
    timestamp: r.timestamp,
    mode: r.mode || 'single',
    probability: r.probability,
    risk_tier: r.riskTier,
    predicted_label: r.predictedLabel,
    latency_ms: r.latencyMs,
    ...r.input,
  }));
  const csv = Papa.unparse(flat);
  const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
  triggerDownload(blob, 'diabetes_risk_session_runs.csv');
}

export function triggerDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}
