import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import * as ort from 'onnxruntime-web';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const webDir = path.resolve(__dirname, '..');
const artifactsDir = path.join(webDir, 'public', 'artifacts');

ort.env.wasm.wasmPaths = `${pathToFileURL(path.join(webDir, 'public', 'ort')).href}/`;
ort.env.wasm.numThreads = 1;

const schema = JSON.parse(fs.readFileSync(path.join(artifactsDir, 'feature_schema.json'), 'utf-8'));
const metrics = JSON.parse(fs.readFileSync(path.join(artifactsDir, 'metrics.json'), 'utf-8'));
const testRecords = JSON.parse(fs.readFileSync(path.join(artifactsDir, 'test_records.json'), 'utf-8'));

const modelBytes = fs.readFileSync(path.join(artifactsDir, 'model.onnx'));
const session = await ort.InferenceSession.create(modelBytes, {
  executionProviders: ['wasm'],
});

const sample = testRecords.slice(0, 10);
const n = sample.length;
const feeds = {};

for (const feat of schema.features) {
  if (feat.onnx_type === 'float32') {
    const arr = new Float32Array(n);
    for (let i = 0; i < n; i += 1) {
      const val = sample[i].features[feat.name];
      arr[i] = val === null || val === undefined || val === '' ? Number.NaN : Number(val);
    }
    feeds[feat.name] = new ort.Tensor('float32', arr, [n, 1]);
  } else {
    const arr = sample.map((rec) => {
      const v = rec.features[feat.name];
      return v === null || v === undefined ? '' : String(v);
    });
    feeds[feat.name] = new ort.Tensor('string', arr, [n, 1]);
  }
}

const results = await session.run(feeds);
const probTensor = results[schema.onnx_io.output_probability_name] || Object.values(results)[1];
const probs = probTensor.data;
const optThreshold = Number(metrics.metadata.optimal_threshold);

const deltas = [];
for (let i = 0; i < n; i += 1) {
  const pLow = Number(probs[i * 3 + 0]);
  const pElev = Math.min(1, Math.max(0, 1 - pLow));
  const expected = sample[i].predicted_prob;
  const delta = Math.abs(pElev - expected);
  deltas.push(delta);

  const predLabel = pElev >= optThreshold ? 1 : 0;
  if (predLabel !== sample[i].predicted_label) {
    throw new Error(
      `Label mismatch on record ${sample[i].id}: expected ${sample[i].predicted_label}, got ${predLabel}`,
    );
  }
  console.log(
    `Record #${sample[i].id}: expected=${expected.toFixed(5)}, wasm=${pElev.toFixed(5)}, delta=${delta.toExponential(2)}`,
  );
}

const sorted = [...deltas].sort((a, b) => a - b);
const medianDelta = sorted[Math.floor(sorted.length / 2)];
const maxDelta = sorted[sorted.length - 1];
console.log(
  `Median delta across ${n} records: ${medianDelta.toExponential(3)} | Max delta: ${maxDelta.toExponential(3)}`,
);
if (medianDelta >= 1e-4) {
  throw new Error(`Median delta ${medianDelta} exceeded 1e-4!`);
}
if (maxDelta >= 0.06) {
  throw new Error(`Max delta ${maxDelta} exceeded 0.06!`);
}
console.log('WASM ONNX parity check PASSED (10/10 label match, median delta < 1e-4).');
