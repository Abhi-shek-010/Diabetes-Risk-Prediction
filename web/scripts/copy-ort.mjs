import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const srcDir = path.resolve(__dirname, '../node_modules/onnxruntime-web/dist');
const destDir = path.resolve(__dirname, '../public/ort');

if (!fs.existsSync(srcDir)) {
  console.warn('[copy-ort] onnxruntime-web/dist not found yet, skipping.');
  process.exit(0);
}

fs.mkdirSync(destDir, { recursive: true });

let copied = 0;
for (const file of fs.readdirSync(srcDir)) {
  if (file.endsWith('.wasm') || file.endsWith('.mjs')) {
    fs.copyFileSync(path.join(srcDir, file), path.join(destDir, file));
    copied += 1;
  }
}
console.log(`[copy-ort] Copied ${copied} ONNX Runtime Web assets to public/ort/`);
