import { useEffect, useMemo, useRef, useState } from "react";
import { decodeFile, encodeWav, frameWindows, openMic, type MicHandle } from "../lib/audio";
import { SR } from "../lib/constants";
import { db, uid, type UserSpecies } from "../lib/db";
import { model } from "../lib/model";
import { submit } from "../lib/sync";
import { useApp } from "../state";
import { Spectrogram } from "./Spectrogram";

interface Clip {
  id: string;
  name: string;
  audio: Float32Array;
  state: "processing" | "ready" | "error";
  exemplars: { emb: Float32Array; start: number }[];
  preview?: Float32Array;
  clearCall: boolean;
  error?: string;
}

const MAX_CLIP_S = 60;
const MAX_EXEMPLARS_PER_CLIP = 6;
const BIRD_WINDOW = 0.3;

/** Pick the windows that actually contain the call: the soundscape head's bird score decides. */
async function processClip(audio: Float32Array) {
  const { windows, starts } = frameWindows(audio.subarray(0, MAX_CLIP_S * SR));
  const outs = [];
  for (let i = 0; i < windows.length; i += 4) outs.push(...(await model.run(windows.slice(i, i + 4))));
  const ranked = outs.map((o, i) => ({ o, start: starts[i] })).sort((a, b) => b.o.soundscape[0] - a.o.soundscape[0]);
  let picked = ranked.filter((r) => r.o.soundscape[0] >= BIRD_WINDOW).slice(0, MAX_EXEMPLARS_PER_CLIP);
  const clearCall = picked.length > 0;
  if (!clearCall) picked = ranked.slice(0, 1);
  return {
    exemplars: picked.map((p) => ({ emb: p.o.embedding, start: p.start })),
    preview: picked[0].o.clean,
    clearCall,
  };
}

async function shrinkPhoto(f: File): Promise<Blob> {
  const img = await createImageBitmap(f);
  const scale = Math.min(1, 1280 / Math.max(img.width, img.height));
  const c = new OffscreenCanvas(Math.round(img.width * scale), Math.round(img.height * scale));
  c.getContext("2d")!.drawImage(img, 0, 0, c.width, c.height);
  return c.convertToBlob({ type: "image/jpeg", quality: 0.85 });
}

export function DocumentView({ onSaved }: { onSaved: () => void }) {
  const app = useApp();
  const [common, setCommon] = useState("");
  const [sci, setSci] = useState("");
  const [notes, setNotes] = useState("");
  const [date, setDate] = useState(() => new Date().toISOString().slice(0, 10));
  const [lat, setLat] = useState("");
  const [lon, setLon] = useState("");
  const [clips, setClips] = useState<Clip[]>([]);
  const [photo, setPhoto] = useState<Blob | null>(null);
  const [recording, setRecording] = useState(false);
  const [saving, setSaving] = useState(false);
  const mic = useRef<MicHandle | null>(null);
  const audioIn = useRef<HTMLInputElement>(null);
  const photoIn = useRef<HTMLInputElement>(null);

  const [sample, setSample] = useState<{ common: string; sci: string; files: string[]; credits: string[] } | null>(null);
  useEffect(() => {
    fetch(`${import.meta.env.BASE_URL}demo/demo.json`).then((r) => (r.ok ? r.json() : null))
      .then((d) => setSample(d?.enroll ?? null)).catch(() => {});
  }, []);

  async function loadSample() {
    if (!sample) return;
    for (const f of sample.files) {
      const blob = await (await fetch(`${import.meta.env.BASE_URL}demo/${f}`)).blob();
      await addClip(await decodeFile(blob), f);
    }
    if (!common) setCommon(sample.common);
    if (!sci) setSci(sample.sci);
  }

  useEffect(() => {
    const h = app.takeHandoff();
    if (h) void addClip(h.audio, h.label);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (app.location && !lat && !lon) {
      setLat(app.location.lat.toFixed(5));
      setLon(app.location.lon.toFixed(5));
    }
  }, [app.location, lat, lon]);

  async function addClip(audio: Float32Array, name: string) {
    const id = uid();
    setClips((cs) => [...cs, { id, name, audio, state: "processing", exemplars: [], clearCall: false }]);
    try {
      const r = await processClip(audio);
      setClips((cs) => cs.map((c) => (c.id === id ? { ...c, ...r, state: "ready" } : c)));
    } catch (e) {
      setClips((cs) => cs.map((c) => (c.id === id ? { ...c, state: "error", error: String(e) } : c)));
    }
  }

  async function toggleRecord() {
    if (recording && mic.current) {
      const audio = await mic.current.stop();
      mic.current = null;
      setRecording(false);
      if (audio.length > SR) await addClip(audio, `Recording ${new Date().toLocaleTimeString()}`);
      else app.toast("Recording too short (needs at least 1 s)");
      return;
    }
    try {
      mic.current = await openMic(MAX_CLIP_S);
      setRecording(true);
    } catch (e) {
      app.toast(`Microphone unavailable: ${(e as Error).message}`);
    }
  }

  async function onAudioFiles(files: FileList | null) {
    for (const f of Array.from(files ?? [])) {
      try {
        await addClip(await decodeFile(f), f.name);
      } catch (e) {
        app.toast(`Could not read ${f.name}: ${(e as Error).message}`);
      }
    }
  }

  const photoUrl = useMemo(() => (photo ? URL.createObjectURL(photo) : null), [photo]);
  useEffect(() => () => { if (photoUrl) URL.revokeObjectURL(photoUrl); }, [photoUrl]);
  const ready = clips.filter((c) => c.state === "ready");
  const exemplars = ready.flatMap((c) => c.exemplars);

  // Does this already sound like something in the library?
  const duplicate = (() => {
    if (exemplars.length === 0) return null;
    const votes = new Map<string, { n: number; sim: number; label: string }>();
    for (const e of exemplars) {
      const [top] = app.lib.match(e.emb, app.context(), { ...app.settings, usePrior: false });
      if (top && top.similarity >= app.settings.threshold) {
        const v = votes.get(top.code) ?? { n: 0, sim: 0, label: top.label };
        v.n++;
        v.sim = Math.max(v.sim, top.similarity);
        votes.set(top.code, v);
      }
    }
    const best = [...votes.values()].sort((a, b) => b.n - a.n)[0];
    return best && best.n >= exemplars.length / 2 ? best : null;
  })();

  const latN = lat.trim() === "" ? null : Number(lat);
  const lonN = lon.trim() === "" ? null : Number(lon);
  const coordsOk = (latN == null && lonN == null) ||
    (latN != null && lonN != null && Math.abs(latN) <= 90 && Math.abs(lonN) <= 180);
  const canSave = common.trim() !== "" && exemplars.length > 0 && coordsOk && !saving && !recording;

  async function save(andSubmit: boolean) {
    setSaving(true);
    try {
      const code = `user:${uid()}`;
      for (const c of ready) await db.putBlob(c.id, encodeWav(c.audio));
      let photoId: string | undefined;
      if (photo) {
        photoId = uid();
        await db.putBlob(photoId, photo);
      }
      let sp: UserSpecies = {
        code,
        common: common.trim(),
        sci: sci.trim(),
        notes: notes.trim(),
        source: "user",
        status: "local",
        photoId,
        createdAt: new Date().toISOString(),
        exemplars: ready.flatMap((c) =>
          c.exemplars.map((e) => ({ emb: e.emb, start: e.start, clipId: c.id, lat: latN, lon: lonN, date }))),
      };
      await db.putSpecies(sp);
      if (andSubmit && app.settings.serverUrl) {
        try {
          sp = await submit(app.settings.serverUrl, sp);
          app.toast(`${sp.common} saved and submitted for review`);
        } catch (e) {
          app.toast(`Saved on this device. Submission failed: ${(e as Error).message}`);
        }
      } else {
        app.toast(`${sp.common} added — it can be identified right away on this device`);
      }
      await app.reloadLibrary();
      setClips([]);
      setCommon(""); setSci(""); setNotes(""); setPhoto(null);
      onSaved();
    } finally {
      setSaving(false);
    }
  }

  return (
    <section className="view">
      <div className="card intro">
        <h2>Document a new call</h2>
        <p className="muted">
          Heard a bird the app doesn't know, or a local dialect? Add 3 or more recordings. The app turns each call
          into a fingerprint and adds it to your library. No retraining needed.
        </p>
      </div>

      <div className="card">
        <h3>Recordings <span className="muted small">({ready.length} ready · {exemplars.length} call fingerprints)</span></h3>
        <ul className="clips">
          {clips.map((c) => (
            <li key={c.id} className="clip">
              <div className="row between">
                <span>{c.name} <span className="muted small">{(c.audio.length / SR).toFixed(1)} s</span></span>
                <button className="btn small ghost" onClick={() => setClips((cs) => cs.filter((x) => x.id !== c.id))}>Remove</button>
              </div>
              {c.state === "processing" && <p className="muted small">Finding calls…</p>}
              {c.state === "error" && <p className="error small">{c.error}</p>}
              {c.state === "ready" && (
                <>
                  {c.preview && <Spectrogram frames={[c.preview]} height={56} />}
                  <p className={`small ${c.clearCall ? "muted" : "warn-text"}`}>
                    {c.clearCall
                      ? `${c.exemplars.length} call window${c.exemplars.length > 1 ? "s" : ""} found`
                      : "No clear bird call found. Using the loudest window; try a cleaner recording."}
                  </p>
                </>
              )}
            </li>
          ))}
        </ul>
        <div className="row gap">
          <button className={`btn ${recording ? "danger" : ""}`} onClick={toggleRecord}>
            {recording ? "Stop recording" : "Record"}
          </button>
          <button className="btn" onClick={() => audioIn.current?.click()} disabled={recording}>Upload audio</button>
          <input ref={audioIn} type="file" accept="audio/*" multiple hidden onChange={(e) => onAudioFiles(e.target.files)} />
          {sample && clips.length === 0 && (
            <button className="btn ghost" onClick={loadSample} title={sample.credits.join("; ")}>
              Load sample clips ({sample.common})
            </button>
          )}
        </div>
        {ready.length > 0 && ready.length < 3 && (
          <p className="muted small">Tip: 3 to 5 recordings, ideally from different individuals, give much more reliable matches.</p>
        )}
        {duplicate && (
          <p className="warn-text small">
            These calls closely match <strong>{duplicate.label}</strong> ({Math.round(duplicate.sim * 100)}%), which is
            already in the library. Make sure this is a different species or dialect.
          </p>
        )}
      </div>

      <div className="card form">
        <label>Common name *<input value={common} onChange={(e) => setCommon(e.target.value)} placeholder="e.g. Rock Wren" /></label>
        <label>Scientific name<input value={sci} onChange={(e) => setSci(e.target.value)} placeholder="e.g. Salpinctes obsoletus" /></label>
        <div className="row gap">
          <label>Latitude<input inputMode="decimal" value={lat} onChange={(e) => setLat(e.target.value)} /></label>
          <label>Longitude<input inputMode="decimal" value={lon} onChange={(e) => setLon(e.target.value)} /></label>
        </div>
        {!coordsOk && <p className="error small">Enter both coordinates (lat ±90, lon ±180) or leave both empty.</p>}
        <label>Date<input type="date" value={date} onChange={(e) => setDate(e.target.value)} /></label>
        <label>Field notes<textarea rows={3} value={notes} onChange={(e) => setNotes(e.target.value)} placeholder="Habitat, behaviour, call type…" /></label>
        <div className="row gap">
          <button className="btn" onClick={() => photoIn.current?.click()}>{photo ? "Change photo" : "Add photo"}</button>
          <input ref={photoIn} type="file" accept="image/*" capture="environment" hidden
            onChange={async (e) => { const f = e.target.files?.[0]; if (f) setPhoto(await shrinkPhoto(f)); }} />
          {photoUrl && <img className="thumb" src={photoUrl} alt="reference" />}
        </div>
      </div>

      <div className="row gap sticky-actions">
        <button className="btn primary" disabled={!canSave} onClick={() => save(false)}>Save to my library</button>
        {app.settings.serverUrl && (
          <button className="btn" disabled={!canSave} onClick={() => save(true)}>Save &amp; submit for review</button>
        )}
      </div>
    </section>
  );
}
