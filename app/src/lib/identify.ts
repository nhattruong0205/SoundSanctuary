import { HOP_S } from "./constants";
import type { Context, Library, Match, MatchSettings } from "./library";
import type { WindowOutput } from "./model";

export interface WindowResult {
  start: number; // seconds into the source
  soundscape: number[]; // [bird, anthro, geo, bio]
  matches: Match[];
  decision: Decision;
  logmel: Float32Array;
  clean: Float32Array;
}

export type Decision =
  | { kind: "species"; code: string; label: string; sci: string; score: number; similarity: number; prior: number }
  | { kind: "unknown"; score: number; nearest: string }
  | { kind: "none" };

export const BIRD_PRESENT = 0.5;
export const ANTHRO_PRESENT = 0.5;

/**
 * Open-set decision: a window is a species only if its best adjusted similarity
 * clears the calibrated threshold. Otherwise, if the soundscape head hears a
 * bird, it's an *unknown* bird (candidate for Document Mode); else nothing.
 */
export function decide(out: WindowOutput, matches: Match[], s: MatchSettings): Decision {
  const top = matches[0];
  if (top && top.score >= s.threshold) {
    return { kind: "species", code: top.code, label: top.label, sci: top.sci, score: top.score,
      similarity: top.similarity, prior: top.prior };
  }
  if (out.soundscape[0] >= BIRD_PRESENT) return { kind: "unknown", score: top?.score ?? 0, nearest: top?.label ?? "" };
  return { kind: "none" };
}

export function analyse(outs: WindowOutput[], starts: number[], lib: Library, ctx: Context, s: MatchSettings): WindowResult[] {
  return outs.map((o, i) => {
    const matches = lib.match(o.embedding, ctx, s);
    return {
      start: starts[i],
      soundscape: Array.from(o.soundscape),
      matches,
      decision: decide(o, matches, s),
      logmel: o.logmel,
      clean: o.clean,
    };
  });
}

export interface BirdEvent {
  key: string; // species code or "unknown"
  code: string | null;
  label: string;
  sci: string;
  start: number;
  end: number; // end of last window (start + 3 s)
  score: number; // best adjusted score
  similarity: number;
  prior: number;
  windows: number[]; // indices into results
  noisy: boolean; // engine/aircraft noise was detected (and gated) during the event
}

/** Merge consecutive windows with the same decision into events. */
export function mergeEvents(results: WindowResult[], hop = HOP_S): BirdEvent[] {
  const events: BirdEvent[] = [];
  results.forEach((r, i) => {
    const d = r.decision;
    if (d.kind === "none") return;
    const key = d.kind === "species" ? d.code : "unknown";
    const last = events[events.length - 1];
    if (last && last.key === key && r.start - (last.end - 3) <= hop + 0.01) {
      last.end = r.start + 3;
      last.windows.push(i);
      last.noisy ||= r.soundscape[1] >= ANTHRO_PRESENT;
      if (d.score > last.score) {
        last.score = d.score;
        if (d.kind === "species") { last.similarity = d.similarity; last.prior = d.prior; }
      }
      return;
    }
    events.push({
      key,
      code: d.kind === "species" ? d.code : null,
      label: d.kind === "species" ? d.label : "Unknown bird",
      sci: d.kind === "species" ? d.sci : d.nearest ? `closest: ${d.nearest}` : "",
      start: r.start,
      end: r.start + 3,
      score: d.score,
      similarity: d.kind === "species" ? d.similarity : d.score,
      prior: d.kind === "species" ? d.prior : 1,
      windows: [i],
      noisy: r.soundscape[1] >= ANTHRO_PRESENT,
    });
  });
  return events;
}

export function meanSoundscape(results: WindowResult[]): number[] {
  const m = [0, 0, 0, 0];
  for (const r of results) r.soundscape.forEach((v, k) => (m[k] += v / results.length));
  return m;
}

export function fmtTime(s: number): string {
  const m = Math.floor(s / 60);
  return `${m}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
}
