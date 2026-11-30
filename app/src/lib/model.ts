import { MODEL_BASE } from "./constants";
import type { WindowOutput, WorkerRequest } from "./model.worker";

export type { WindowOutput };

type Req = WorkerRequest extends infer T ? (T extends unknown ? Omit<T, "id"> : never) : never;
type Pending = { resolve: (v: any) => void; reject: (e: Error) => void };

/** Promise wrapper around the inference worker. */
class Model {
  private worker: Worker | null = null;
  private seq = 0;
  private pending = new Map<number, Pending>();
  private ready: Promise<{ loadMs: number; threads: number }> | null = null;
  lastMsPerWindow = 0;

  private call(msg: Req, transfer: Transferable[] = []) {
    if (!this.worker) {
      this.worker = new Worker(new URL("./model.worker.ts", import.meta.url), { type: "module" });
      this.worker.onmessage = (e) => {
        const p = this.pending.get(e.data.id);
        if (!p) return;
        this.pending.delete(e.data.id);
        e.data.ok ? p.resolve(e.data) : p.reject(new Error(e.data.error));
      };
    }
    const id = ++this.seq;
    return new Promise<any>((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.worker!.postMessage({ ...msg, id }, transfer);
    });
  }

  load(modelFile: string) {
    if (!this.ready) {
      const base = new URL(import.meta.env.BASE_URL, location.href).href;
      this.ready = this.call({
        type: "init",
        modelUrl: new URL(`${MODEL_BASE}${modelFile}`, location.href).href,
        wasmBase: `${base}ort/`,
      });
    }
    return this.ready;
  }

  /** Embed 3 s windows (32 kHz). Windows are copied, so callers keep their arrays. */
  async run(windows: Float32Array[]): Promise<WindowOutput[]> {
    if (!this.ready) throw new Error("call load() first");
    await this.ready;
    const copies = windows.map((w) => w.slice());
    const r = await this.call({ type: "run", windows: copies }, copies.map((c) => c.buffer));
    this.lastMsPerWindow = r.msPerWindow;
    return r.outs;
  }
}

export const model = new Model();
