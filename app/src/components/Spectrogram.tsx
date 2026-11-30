import { useEffect, useRef } from "react";

const N_MELS = 64;

// Perceptual dark-to-bright ramp (forest night -> moss -> pollen).
const STOPS: [number, number, number][] = [
  [12, 22, 20], [25, 58, 51], [42, 104, 82], [104, 156, 84], [214, 196, 96], [250, 240, 200],
];
function colour(t: number): [number, number, number] {
  const x = Math.max(0, Math.min(1, t)) * (STOPS.length - 1);
  const i = Math.min(STOPS.length - 2, Math.floor(x));
  const f = x - i;
  const a = STOPS[i], b = STOPS[i + 1];
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
}

/** Renders one or more consecutive 64 x T log-mel frames (low frequencies at the bottom). */
export function Spectrogram({ frames, height = 96, dynamicRange = 9 }: {
  frames: Float32Array[];
  height?: number;
  dynamicRange?: number; // in natural-log units (~4.3 dB each)
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = ref.current;
    if (!c || frames.length === 0) return;
    const T = frames[0].length / N_MELS;
    const W = T * frames.length;
    c.width = W;
    c.height = N_MELS;
    const ctx = c.getContext("2d")!;
    const img = ctx.createImageData(W, N_MELS);
    let max = -Infinity;
    for (const f of frames) for (let i = 0; i < f.length; i++) if (f[i] > max) max = f[i];
    const min = max - dynamicRange;
    frames.forEach((f, k) => {
      for (let m = 0; m < N_MELS; m++) {
        for (let t = 0; t < T; t++) {
          const [r, g, b] = colour((f[m * T + t] - min) / dynamicRange);
          const p = ((N_MELS - 1 - m) * W + k * T + t) * 4;
          img.data[p] = r; img.data[p + 1] = g; img.data[p + 2] = b; img.data[p + 3] = 255;
        }
      }
    });
    ctx.putImageData(img, 0, 0);
  }, [frames, dynamicRange]);
  return <canvas ref={ref} className="spectrogram" style={{ height }} aria-label="spectrogram" />;
}
