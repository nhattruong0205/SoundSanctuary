import { describe, expect, it } from "vitest";
import { frameWindows } from "./audio";
import { SAMPLES, SR } from "./constants";
import { decide, mergeEvents, type WindowResult } from "./identify";
import { haversineKm, Library, type LibrarySpecies } from "./library";

const unit = (i: number, n = 8) => {
  const v = new Float32Array(n);
  v[i] = 1;
  return v;
};

function lib(species: Partial<LibrarySpecies>[]): Library {
  const l = new Library();
  l.species = species.map((s, i) => ({
    code: `s${i}`, common: `S${i}`, sci: "", source: "builtin", vectors: [], observations: [], credits: [], geoIndex: null, ...s,
  })) as LibrarySpecies[];
  return l;
}

const settings = { threshold: 0.6, priorWeight: 0.1, usePrior: true };
const noCtx = { lat: null, lon: null, date: new Date("2026-06-01") };

describe("frameWindows", () => {
  it("pads short audio to one window", () => {
    const { windows, starts } = frameWindows(new Float32Array(SR));
    expect(windows).toHaveLength(1);
    expect(windows[0]).toHaveLength(SAMPLES);
    expect(starts).toEqual([0]);
  });
  it("hops 1.5 s and keeps a long-enough tail", () => {
    const { starts } = frameWindows(new Float32Array(SR * 7));
    expect(starts).toEqual([0, 1.5, 3, 4.5]);
  });
});

describe("matching", () => {
  it("ranks by max cosine over exemplars", () => {
    const l = lib([{ vectors: [unit(0)] }, { vectors: [unit(1), unit(2)] }]);
    const m = l.match(unit(2), noCtx, settings);
    expect(m[0].code).toBe("s1");
    expect(m[0].similarity).toBeCloseTo(1);
  });
  it("penalises species recorded far away / out of season (user species)", () => {
    const here = { lat: 37.7, lon: -119.5, date: new Date("2026-06-01") };
    const l = lib([
      { vectors: [unit(0)], observations: [{ lat: -33.9, lon: 151.2, date: "2026-01-01" }] },
      { vectors: [unit(0)], observations: [{ lat: 37.8, lon: -119.4, date: "2026-05-20" }] },
    ]);
    const m = l.match(unit(0), here, settings);
    expect(m[0].code).toBe("s1");
    expect(m[1].prior).toBeLessThan(0.35);
  });
  it("haversine is sane", () => {
    expect(haversineKm(0, 0, 0, 1)).toBeCloseTo(111.2, 0);
  });
});

describe("open-set decision and event merging", () => {
  const out = (bird: number) => ({
    embedding: new Float32Array(8), soundscape: new Float32Array([bird, 0, 0, 0]),
    logmel: new Float32Array(), clean: new Float32Array(),
  });
  it("unknown bird when below threshold but a bird is heard", () => {
    const m = [{ code: "a", label: "A", sci: "", similarity: 0.4, prior: 1, score: 0.4 }];
    expect(decide(out(0.9), m, settings).kind).toBe("unknown");
    expect(decide(out(0.1), m, settings).kind).toBe("none");
    expect(decide(out(0.1), [{ ...m[0], score: 0.8 }], settings).kind).toBe("species");
  });
  it("merges consecutive windows of the same species", () => {
    const r = (start: number, code: string | null): WindowResult => ({
      start, soundscape: [1, 0, 0, 0], matches: [], logmel: new Float32Array(), clean: new Float32Array(),
      decision: code
        ? { kind: "species", code, label: code, sci: "", score: 0.8, similarity: 0.8, prior: 1 }
        : { kind: "unknown", score: 0.3, nearest: "" },
    });
    const ev = mergeEvents([r(0, "a"), r(1.5, "a"), r(3, null), r(4.5, "a")]);
    expect(ev.map((e) => [e.key, e.start, e.end])).toEqual([["a", 0, 4.5], ["unknown", 3, 6], ["a", 4.5, 7.5]]);
  });
});
