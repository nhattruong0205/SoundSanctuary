import { HOP_S, SAMPLES, SR } from "./constants";

/** Decode any browser-supported audio file to mono Float32 at 32 kHz. */
export async function decodeFile(file: Blob): Promise<Float32Array> {
  const buf = await file.arrayBuffer();
  const ctx = new AudioContext();
  try {
    const audio = await ctx.decodeAudioData(buf);
    return await resampleBuffer(audio, SR);
  } finally {
    void ctx.close();
  }
}

async function resampleBuffer(audio: AudioBuffer, sr: number): Promise<Float32Array> {
  const length = Math.max(1, Math.ceil(audio.duration * sr));
  const off = new OfflineAudioContext(1, length, sr);
  const src = off.createBufferSource();
  src.buffer = audio; // multi-channel input is down-mixed to the 1-channel destination
  src.connect(off.destination);
  src.start();
  const out = await off.startRendering();
  return out.getChannelData(0).slice();
}

/** Linear-interpolation resampler, used only when the mic context can't run at 32 kHz. */
export function resampleLinear(x: Float32Array, from: number, to: number): Float32Array {
  if (from === to) return x;
  const n = Math.floor((x.length * to) / from);
  const out = new Float32Array(n);
  const r = from / to;
  for (let i = 0; i < n; i++) {
    const p = i * r;
    const j = Math.floor(p);
    const f = p - j;
    out[i] = (x[j] ?? 0) * (1 - f) + (x[j + 1] ?? x[j] ?? 0) * f;
  }
  return out;
}

/** Slice into 3 s windows with HOP_S hop; the tail is zero-padded. */
export function frameWindows(x: Float32Array, hopS = HOP_S): { windows: Float32Array[]; starts: number[] } {
  const hop = Math.round(hopS * SR);
  const windows: Float32Array[] = [];
  const starts: number[] = [];
  if (x.length <= SAMPLES) {
    const w = new Float32Array(SAMPLES);
    w.set(x);
    return { windows: [w], starts: [0] };
  }
  let s = 0;
  for (; s + SAMPLES <= x.length; s += hop) {
    windows.push(x.slice(s, s + SAMPLES));
    starts.push(s / SR);
  }
  if (x.length - s > SAMPLES / 2) {
    const w = new Float32Array(SAMPLES);
    w.set(x.subarray(s));
    windows.push(w);
    starts.push(s / SR);
  }
  return { windows, starts };
}

export function rms(x: Float32Array): number {
  let s = 0;
  for (let i = 0; i < x.length; i++) s += x[i] * x[i];
  return Math.sqrt(s / Math.max(1, x.length));
}

/** 16-bit PCM WAV encoder (for saving clips to the library / submissions). */
export function encodeWav(x: Float32Array, sr = SR): Blob {
  const buf = new ArrayBuffer(44 + x.length * 2);
  const v = new DataView(buf);
  const str = (o: number, s: string) => [...s].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
  str(0, "RIFF"); v.setUint32(4, 36 + x.length * 2, true); str(8, "WAVE");
  str(12, "fmt "); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, sr, true); v.setUint32(28, sr * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  str(36, "data"); v.setUint32(40, x.length * 2, true);
  for (let i = 0; i < x.length; i++) v.setInt16(44 + i * 2, Math.max(-1, Math.min(1, x[i])) * 0x7fff, true);
  return new Blob([buf], { type: "audio/wav" });
}

const WORKLET = `
class Tap extends AudioWorkletProcessor {
  constructor() { super(); this.buf = new Float32Array(4096); this.n = 0; }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (ch) {
      for (let i = 0; i < ch.length; i++) {
        this.buf[this.n++] = ch[i];
        if (this.n === this.buf.length) { this.port.postMessage(this.buf.slice()); this.n = 0; }
      }
    }
    return true;
  }
}
registerProcessor("tap", Tap);`;

export interface MicHandle {
  stop(): Promise<Float32Array>; // returns everything recorded (32 kHz)
  latest(seconds: number): Float32Array; // most recent audio (32 kHz)
  elapsed(): number;
  level(): number;
}

/**
 * Open the microphone. Echo cancellation, noise suppression and AGC are turned
 * off: they are tuned for speech and smear the 4–8 kHz band birds live in.
 */
export async function openMic(maxSeconds = 600): Promise<MicHandle> {
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: 1 },
  });
  let ctx: AudioContext;
  try {
    ctx = new AudioContext({ sampleRate: SR });
  } catch {
    ctx = new AudioContext();
  }
  const url = URL.createObjectURL(new Blob([WORKLET], { type: "application/javascript" }));
  await ctx.audioWorklet.addModule(url);
  URL.revokeObjectURL(url);
  const src = ctx.createMediaStreamSource(stream);
  const node = new AudioWorkletNode(ctx, "tap");
  const mute = ctx.createGain();
  mute.gain.value = 0;
  src.connect(node).connect(mute).connect(ctx.destination);

  const cap = maxSeconds * SR;
  const store = new Float32Array(cap);
  let n = 0;
  let lvl = 0;
  const t0 = performance.now();
  node.port.onmessage = (e: MessageEvent<Float32Array>) => {
    const chunk = resampleLinear(e.data, ctx.sampleRate, SR);
    lvl = 0.8 * lvl + 0.2 * rms(chunk);
    if (n + chunk.length > cap) {
      // keep the most recent audio: shift left by one chunk
      store.copyWithin(0, chunk.length);
      n -= chunk.length;
    }
    store.set(chunk, n);
    n += chunk.length;
  };
  return {
    latest(seconds) {
      const k = Math.min(n, Math.round(seconds * SR));
      return store.slice(n - k, n);
    },
    elapsed: () => (performance.now() - t0) / 1000,
    level: () => lvl,
    async stop() {
      node.port.onmessage = null;
      stream.getTracks().forEach((t) => t.stop());
      await ctx.close();
      return store.slice(0, n);
    },
  };
}
