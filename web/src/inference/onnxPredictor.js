import * as ort from 'onnxruntime-web';

let sessionPromise = null;
let schemaCache = null;
let metricsCache = null;

function getBaseUrl() {
  const base = import.meta.env.BASE_URL || '/';
  return base.endsWith('/') ? base : `${base}/`;
}

export async function loadSchema() {
  if (schemaCache) return schemaCache;
  const res = await fetch(`${getBaseUrl()}artifacts/feature_schema.json`);
  if (!res.ok) throw new Error(`Failed to load feature_schema.json (${res.status})`);
  schemaCache = await res.json();
  return schemaCache;
}

export async function loadMetrics() {
  if (metricsCache) return metricsCache;
  const res = await fetch(`${getBaseUrl()}artifacts/metrics.json`);
  if (!res.ok) throw new Error(`Failed to load metrics.json (${res.status})`);
  metricsCache = await res.json();
  return metricsCache;
}

export async function getOnnxSession() {
  if (sessionPromise) return sessionPromise;

  const baseUrl = getBaseUrl();
  ort.env.wasm.wasmPaths = `${baseUrl}ort/`;
  // GitHub Pages does not send COOP/COEP headers; single-threaded WASM avoids SharedArrayBuffer errors.
  ort.env.wasm.numThreads = 1;

  sessionPromise = ort.InferenceSession.create(`${baseUrl}artifacts/model.onnx`, {
    executionProviders: ['wasm'],
  });
  return sessionPromise;
}

export function normalizeNumericInput(rawVal, zeroInvalid = false) {
  if (rawVal === '' || rawVal === null || rawVal === undefined) {
    return Number.NaN;
  }
  const num = Number(rawVal);
  if (Number.isNaN(num)) return Number.NaN;
  if (zeroInvalid && num === 0) return Number.NaN;
  return num;
}

export function buildOnnxFeeds(records, schema) {
  const n = records.length;
  const feeds = {};

  for (const feat of schema.features) {
    if (feat.onnx_type === 'float32') {
      const arr = new Float32Array(n);
      for (let i = 0; i < n; i += 1) {
        arr[i] = normalizeNumericInput(records[i]?.[feat.name], feat.zero_invalid);
      }
      feeds[feat.name] = new ort.Tensor('float32', arr, [n, 1]);
    } else {
      const arr = new Array(n);
      for (let i = 0; i < n; i += 1) {
        const val = records[i]?.[feat.name];
        arr[i] = val === null || val === undefined ? '' : String(val);
      }
      feeds[feat.name] = new ort.Tensor('string', arr, [n, 1]);
    }
  }
  return feeds;
}

export function assignRiskTier(pElev, pHigh, thresholds) {
  const lowMax = Number(thresholds?.low_max ?? 0.19);
  const moderateMax = Number(thresholds?.moderate_max ?? 0.37);
  if (pElev < lowMax) return 'Low';
  if (pHigh >= moderateMax || pElev >= 0.85) return 'High';
  return 'Moderate';
}

export async function predictBatch(recordsArray) {
  if (!Array.isArray(recordsArray) || recordsArray.length === 0) {
    return [];
  }

  const [session, schema, metrics] = await Promise.all([
    getOnnxSession(),
    loadSchema(),
    loadMetrics(),
  ]);

  const feeds = buildOnnxFeeds(recordsArray, schema);
  const t0 = performance.now();
  const results = await session.run(feeds);
  const latencyMs = Number((performance.now() - t0).toFixed(2));

  const probName = schema.onnx_io?.output_probability_name || 'output_probability';
  const probTensor = results[probName] || Object.values(results)[1];
  const probData = probTensor.data;
  const nClasses = schema.target?.classes?.length || 3;

  const optThreshold = Number(metrics?.metadata?.optimal_threshold ?? 0.19);
  const riskTiers = metrics?.metadata?.risk_tier_thresholds ?? { low_max: 0.19, moderate_max: 0.37 };

  const predictions = [];
  for (let i = 0; i < recordsArray.length; i += 1) {
    const pLow = Number(probData[i * nClasses + 0]);
    const pMod = Number(probData[i * nClasses + 1]);
    const pHigh = Number(probData[i * nClasses + 2]);
    const pElev = Math.min(1, Math.max(0, 1 - pLow));

    predictions.push({
      probability: Number(pElev.toFixed(5)),
      classProbs: {
        Low: Number(pLow.toFixed(5)),
        Moderate: Number(pMod.toFixed(5)),
        High: Number(pHigh.toFixed(5)),
      },
      predictedLabel: pElev >= optThreshold ? 1 : 0,
      riskTier: assignRiskTier(pElev, pHigh, riskTiers),
      latencyMs,
    });
  }

  return predictions;
}

export async function predictSingle(record) {
  const [res] = await predictBatch([record]);
  return res;
}
