// Copy the onnxruntime-web WASM runtime into public/ort so it is served (and cached) locally.
import { copyFileSync, mkdirSync, readdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const src = join(root, "node_modules/onnxruntime-web/dist");
const dst = join(root, "public/ort");
mkdirSync(dst, { recursive: true });
for (const f of readdirSync(src)) {
  if (/^ort-wasm-simd-threaded\.(wasm|mjs)$/.test(f)) copyFileSync(join(src, f), join(dst, f));
}
console.log("copied onnxruntime-web wasm ->", dst);
