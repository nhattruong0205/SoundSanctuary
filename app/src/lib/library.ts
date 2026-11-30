// Reference library + nearest-neighbour matching with geographic/seasonal priors.
import { MODEL_BASE } from "./constants";
import { db, type Observation, type SpeciesSource, type UserSpecies } from "./db";

export interface LibrarySpecies {
  code: string;
  common: string;
  sci: string;
  family?: string;
  source: SpeciesSource;
  status?: UserSpecies["status"];
  vectors: Float32Array[];
  observations: Observation[]; // where/when the exemplars were recorded
  credits: string[]; // recordist / licence lines for built-in exemplars
  geoIndex: number | null; // row in the BirdNET range grid (built-ins only)
}

interface GeoGrid {
  data: Uint8Array;
  lat0: number;
  lon0: number;
  step: number;
  nlat: number;
  nlon: number;
  months: number;
}

export interface LibraryMeta {
  version: string;
  model: { file: string; sizeBytes: number; quantization: string };
  threshold: number;
  priorWeight: number;
  eval?: Record<string, unknown>;
}

interface LibraryJson extends LibraryMeta {
  geo: Omit<GeoGrid, "data"> & { file: string; species: string[] };
  species: {
    code: string;
    common: string;
    sci: string;
    family: string;
    exemplars: { e: string; rec: string; recordist: string; license: string; lat: number | null; lon: number | null }[];
  }[];
}

export interface Match {
  code: string;
  label: string;
  sci: string;
  similarity: number; // raw cosine to the closest exemplar
  prior: number; // 0..1 how plausible here & now (1 = no information / in range)
  score: number; // similarity adjusted by prior
}

export interface Context {
  lat: number | null;
  lon: number | null;
  date: Date;
}

export interface MatchSettings {
  threshold: number;
  priorWeight: number;
  usePrior: boolean;
}

function decodeVec(b64: string): Float32Array {
  const bin = atob(b64);
  const v = new Float32Array(bin.length);
  let n = 0;
  for (let i = 0; i < bin.length; i++) {
    const x = ((bin.charCodeAt(i) << 24) >> 24) / 127; // int8
    v[i] = x;
    n += x * x;
  }
  n = Math.sqrt(n) || 1;
  for (let i = 0; i < v.length; i++) v[i] /= n;
  return v;
}

export function dot(a: Float32Array, b: Float32Array): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

const RAD = Math.PI / 180;
export function haversineKm(lat1: number, lon1: number, lat2: number, lon2: number): number {
  const a = Math.sin(((lat2 - lat1) * RAD) / 2) ** 2 +
    Math.cos(lat1 * RAD) * Math.cos(lat2 * RAD) * Math.sin(((lon2 - lon1) * RAD) / 2) ** 2;
  return 2 * 6371 * Math.asin(Math.sqrt(a));
}

function dayOfYear(d: Date): number {
  return Math.floor((Date.UTC(d.getFullYear(), d.getMonth(), d.getDate()) - Date.UTC(d.getFullYear(), 0, 0)) / 864e5);
}

export class Library {
  species: LibrarySpecies[] = [];
  meta!: LibraryMeta;
  private geo: GeoGrid | null = null;

  static async load(): Promise<Library> {
    const lib = new Library();
    const j: LibraryJson = await (await fetch(`${MODEL_BASE}library.json`)).json();
    lib.meta = { version: j.version, model: j.model, threshold: j.threshold, priorWeight: j.priorWeight, eval: j.eval };
    try {
      const buf = await (await fetch(`${MODEL_BASE}${j.geo.file}`)).arrayBuffer();
      lib.geo = { ...j.geo, data: new Uint8Array(buf) };
    } catch {
      lib.geo = null; // priors are optional
    }
    const gIdx = new Map(j.geo.species.map((c, i) => [c, i]));
    lib.species = j.species.map((s) => ({
      code: s.code,
      common: s.common,
      sci: s.sci,
      family: s.family,
      source: "builtin" as const,
      vectors: s.exemplars.map((e) => decodeVec(e.e)),
      observations: [],
      credits: [...new Set(s.exemplars.map((e) => `${e.rec} · ${e.recordist} · ${e.license}`))],
      geoIndex: gIdx.get(s.code) ?? null,
    }));
    await lib.refreshUser();
    return lib;
  }

  /** Re-read user-documented and shared species from IndexedDB. */
  async refreshUser() {
    const user = await db.allSpecies();
    this.species = this.species.filter((s) => s.source === "builtin");
    for (const u of user) {
      if (u.status === "rejected" || u.exemplars.length === 0) continue;
      this.species.push({
        code: u.code,
        common: u.common,
        sci: u.sci,
        source: u.source,
        status: u.status,
        vectors: u.exemplars.map((e) => e.emb),
        observations: u.exemplars,
        credits: [],
        geoIndex: null,
      });
    }
  }

  /**
   * How plausible a species is at this place and time, in [0, 1].
   * Built-ins: BirdNET's eBird-trained range model, pre-computed on a 5° grid per month.
   * User species: a kernel around where/when their exemplars were recorded (σ ≈ 400 km,
   * ±45 days), with a floor because a handful of recordings says little about the range.
   */
  prior(sp: LibrarySpecies, ctx: Context): number {
    if (ctx.lat == null || ctx.lon == null) return 1;
    if (sp.geoIndex != null && this.geo) {
      const g = this.geo;
      const i = Math.min(g.nlat - 1, Math.max(0, Math.floor((ctx.lat - g.lat0) / g.step)));
      const j = Math.min(g.nlon - 1, Math.max(0, Math.floor((((ctx.lon - g.lon0) % 360) + 360) % 360 / g.step)));
      const m = ctx.date.getMonth();
      const p = g.data[((sp.geoIndex * g.months + m) * g.nlat + i) * g.nlon + j] / 255;
      return Math.min(1, Math.sqrt(p / 0.05)); // BirdNET treats p >= ~0.03 as "present"
    }
    const obs = sp.observations.filter((o) => o.lat != null && o.lon != null);
    if (obs.length === 0) return 1;
    const doy = dayOfYear(ctx.date);
    let best = 0;
    for (const o of obs) {
      const d = haversineKm(ctx.lat, ctx.lon, o.lat!, o.lon!);
      let dd = Math.abs(dayOfYear(new Date(o.date)) - doy);
      dd = Math.min(dd, 365 - dd);
      best = Math.max(best, Math.exp(-(d * d) / (2 * 400 * 400)) * Math.exp(-(dd * dd) / (2 * 45 * 45)));
    }
    return 0.3 + 0.7 * best;
  }

  /** Rank species for one embedding. */
  match(emb: Float32Array, ctx: Context, s: MatchSettings, topK = 3): Match[] {
    const out: Match[] = [];
    for (const sp of this.species) {
      let sim = -1;
      for (const v of sp.vectors) sim = Math.max(sim, dot(emb, v));
      const prior = s.usePrior ? this.prior(sp, ctx) : 1;
      out.push({
        code: sp.code,
        label: sp.common,
        sci: sp.sci,
        similarity: sim,
        prior,
        score: sim + s.priorWeight * (prior - 1),
      });
    }
    out.sort((a, b) => b.score - a.score);
    return out.slice(0, topK);
  }

  get(code: string) {
    return this.species.find((s) => s.code === code);
  }
}
