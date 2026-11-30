/// <reference lib="webworker" />
// Runs the SoundSanctuary ONNX model off the UI thread with onnxruntime-web (WASM).
import * as ort from "onnxruntime-web/wasm";
import { SAMPLES } from "./constants";

let session: ort.InferenceSession | null = null;

export type WorkerRequest =
  | { id: number; type: "init"; modelUrl: string; wasmBase: string }
  | { id: number; type: "run"; windows: Float32Array[] };

export interface WindowOutput {
  embedding: Float32Array; // 1024-d, centred + L2-normalised
  soundscape: Float32Array; // [bird, anthro, geo, bio]
  logmel: Float32Array; // 64 x 299 raw
  clean: Float32Array; // 64 x 299 after noise gate
}

const post = (msg: unknown, transfer: Transferable[] = []) =>
  (self as unknown as DedicatedWorkerGlobalScope).postMessage(msg, transfer);

self.onmessage = async (e: MessageEvent<WorkerRequest>) => {
  const req = e.data;
  try {
    if (req.type === "init") {
      ort.env.wasm.wasmPaths = req.wasmBase;
      ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;
      const t0 = performance.now();
      session = await ort.InferenceSession.create(req.modelUrl, {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      });
      // warm-up run so the first real window isn't slow
      const zeros = new ort.Tensor("float32", new Float32Array(SAMPLES), [1, SAMPLES]);
      await session.run({ [session.inputNames[0]]: zeros });
      post({ id: req.id, ok: true, loadMs: performance.now() - t0, threads: ort.env.wasm.numThreads });
      return;
    }
    if (!session) throw new Error("model not loaded");
    const outs: WindowOutput[] = [];
    const t0 = performance.now();
    for (const w of req.windows) {
      const input = new ort.Tensor("float32", w, [1, SAMPLES]);
      const r = await session.run({ [session.inputNames[0]]: input });
      outs.push({
        embedding: r.embedding.data as Float32Array,
        soundscape: r.soundscape.data as Float32Array,
        logmel: r.logmel.data as Float32Array,
        clean: r.clean.data as Float32Array,
      });
    }
    const ms = (performance.now() - t0) / Math.max(1, req.windows.length);
    post({ id: req.id, ok: true, outs, msPerWindow: ms },
      outs.flatMap((o) => [o.embedding.buffer, o.soundscape.buffer, o.logmel.buffer, o.clean.buffer]));
  } catch (err) {
    post({ id: req.id, ok: false, error: String(err) });
  }
};
