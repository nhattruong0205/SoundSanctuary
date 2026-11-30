// Minimal promise wrapper over IndexedDB. Everything the user creates lives here,
// so the app keeps working with no network.

export interface Observation {
  lat: number | null;
  lon: number | null;
  date: string; // ISO date
}

export interface StoredExemplar extends Observation {
  emb: Float32Array;
  clipId: string;
  start: number; // seconds into the clip
}

export type SpeciesSource = "builtin" | "user" | "shared";
export type ReviewStatus = "local" | "submitted" | "approved" | "rejected";

export interface UserSpecies {
  code: string; // "user:<uuid>" or "shared:<server id>"
  common: string;
  sci: string;
  notes: string;
  source: Exclude<SpeciesSource, "builtin">;
  status: ReviewStatus;
  serverId?: string;
  photoId?: string;
  exemplars: StoredExemplar[];
  createdAt: string;
  reviewNote?: string;
}

export interface Detection {
  id: string;
  time: string; // wall-clock ISO
  source: string; // "mic" or file name
  offset: number; // seconds into the source
  code: string | null; // null = unknown bird
  label: string;
  score: number;
  lat: number | null;
  lon: number | null;
  soundscape: number[];
}

const DB = "soundsanctuary";
const VERSION = 1;
let dbp: Promise<IDBDatabase> | null = null;

function open(): Promise<IDBDatabase> {
  if (!dbp) {
    dbp = new Promise((resolve, reject) => {
      const r = indexedDB.open(DB, VERSION);
      r.onupgradeneeded = () => {
        const db = r.result;
        db.createObjectStore("species", { keyPath: "code" });
        db.createObjectStore("blobs"); // clips and photos, keyed by id
        db.createObjectStore("detections", { keyPath: "id" });
        db.createObjectStore("kv");
      };
      r.onsuccess = () => resolve(r.result);
      r.onerror = () => reject(r.error);
    });
  }
  return dbp;
}

async function tx<T>(store: string, mode: IDBTransactionMode, fn: (s: IDBObjectStore) => IDBRequest<T>): Promise<T> {
  const db = await open();
  return new Promise((resolve, reject) => {
    const t = db.transaction(store, mode);
    const req = fn(t.objectStore(store));
    t.oncomplete = () => resolve(req.result);
    t.onerror = () => reject(t.error);
    t.onabort = () => reject(t.error);
  });
}

export const db = {
  allSpecies: () => tx<UserSpecies[]>("species", "readonly", (s) => s.getAll()),
  putSpecies: (sp: UserSpecies) => tx("species", "readwrite", (s) => s.put(sp)),
  deleteSpecies: (code: string) => tx("species", "readwrite", (s) => s.delete(code)),
  putBlob: (id: string, b: Blob) => tx("blobs", "readwrite", (s) => s.put(b, id)),
  getBlob: (id: string) => tx<Blob | undefined>("blobs", "readonly", (s) => s.get(id)),
  deleteBlob: (id: string) => tx("blobs", "readwrite", (s) => s.delete(id)),
  addDetection: (d: Detection) => tx("detections", "readwrite", (s) => s.put(d)),
  allDetections: () => tx<Detection[]>("detections", "readonly", (s) => s.getAll()),
  clearDetections: () => tx("detections", "readwrite", (s) => s.clear()),
  get: <T>(k: string) => tx<T | undefined>("kv", "readonly", (s) => s.get(k)),
  set: (k: string, v: unknown) => tx("kv", "readwrite", (s) => s.put(v, k)),
};

export const uid = () => crypto.randomUUID();
