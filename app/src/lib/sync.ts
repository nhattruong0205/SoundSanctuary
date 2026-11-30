// Optional sharing: Document-Mode species are submitted to a review server; once an
// editor approves them they flow back to every device as "shared" species.
// Everything else in the app works without this.
import { encodeWav } from "./audio";
import { db, type UserSpecies } from "./db";

function vecToB64(v: Float32Array): string {
  let s = "";
  for (let i = 0; i < v.length; i++) s += String.fromCharCode(Math.max(-127, Math.min(127, Math.round(v[i] * 127))) & 0xff);
  return btoa(s);
}

function b64ToVec(b64: string): Float32Array {
  const bin = atob(b64);
  const v = new Float32Array(bin.length);
  let n = 0;
  for (let i = 0; i < bin.length; i++) {
    v[i] = ((bin.charCodeAt(i) << 24) >> 24) / 127;
    n += v[i] * v[i];
  }
  n = Math.sqrt(n) || 1;
  return v.map((x) => x / n);
}

async function blobToB64(b: Blob): Promise<string> {
  const bytes = new Uint8Array(await b.arrayBuffer());
  let s = "";
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(s);
}

async function clientId(): Promise<string> {
  let id = await db.get<string>("clientId");
  if (!id) {
    id = crypto.randomUUID();
    await db.set("clientId", id);
  }
  return id;
}

export async function submit(server: string, sp: UserSpecies): Promise<UserSpecies> {
  const clipIds = [...new Set(sp.exemplars.map((e) => e.clipId))];
  const clips = [];
  for (const id of clipIds) {
    const b = await db.getBlob(id);
    if (b) clips.push({ id, wav: await blobToB64(b) });
  }
  const photo = sp.photoId ? await db.getBlob(sp.photoId) : undefined;
  const body = {
    client_id: await clientId(),
    common: sp.common,
    sci: sp.sci,
    notes: sp.notes,
    exemplars: sp.exemplars.map((e) => ({ e: vecToB64(e.emb), lat: e.lat, lon: e.lon, date: e.date, clip: e.clipId, start: e.start })),
    clips,
    photo: photo ? { type: photo.type, data: await blobToB64(photo) } : null,
  };
  const r = await fetch(`${server.replace(/\/$/, "")}/api/submissions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!r.ok) throw new Error(`server said ${r.status}`);
  const { id } = await r.json();
  const updated: UserSpecies = { ...sp, status: "submitted", serverId: id };
  await db.putSpecies(updated);
  return updated;
}

interface ServerSpecies {
  id: string;
  common: string;
  sci: string;
  notes: string;
  status: "pending" | "approved" | "rejected";
  review_note?: string;
  exemplars: { e: string; lat: number | null; lon: number | null; date: string }[];
}

/** Pull approved species and the review status of our own submissions. */
export async function sync(server: string): Promise<{ added: number; updated: number }> {
  const base = server.replace(/\/$/, "");
  const mine = (await db.allSpecies()).filter((s) => s.source === "user" && s.serverId);
  const ids = mine.map((s) => s.serverId).join(",");
  const [lib, status] = await Promise.all([
    fetch(`${base}/api/library`).then((r) => r.json() as Promise<ServerSpecies[]>),
    ids ? fetch(`${base}/api/submissions/status?ids=${ids}`).then((r) => r.json() as Promise<ServerSpecies[]>) : [],
  ]);
  let updated = 0;
  for (const s of status) {
    const own = mine.find((m) => m.serverId === s.id);
    const next = s.status === "approved" ? "approved" : s.status === "rejected" ? "rejected" : "submitted";
    if (own && own.status !== next) {
      await db.putSpecies({ ...own, status: next, reviewNote: s.review_note });
      updated++;
    }
  }
  const ownIds = new Set(mine.map((m) => m.serverId));
  const existing = new Set((await db.allSpecies()).map((s) => s.code));
  let added = 0;
  for (const s of lib) {
    if (ownIds.has(s.id)) continue; // our own species is already stored locally
    const code = `shared:${s.id}`;
    if (!existing.has(code)) added++;
    await db.putSpecies({
      code,
      common: s.common,
      sci: s.sci,
      notes: s.notes,
      source: "shared",
      status: "approved",
      serverId: s.id,
      exemplars: s.exemplars.map((e) => ({ emb: b64ToVec(e.e), lat: e.lat, lon: e.lon, date: e.date, clipId: "", start: 0 })),
      createdAt: new Date().toISOString(),
    });
  }
  return { added, updated };
}

export { encodeWav };
