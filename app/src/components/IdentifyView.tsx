import { useEffect, useMemo, useRef, useState } from "react";
import { decodeFile, frameWindows, openMic, type MicHandle } from "../lib/audio";
import { HOP_S, SEG_S, SR } from "../lib/constants";
import { db, uid, type Detection } from "../lib/db";
import { analyse, fmtTime, meanSoundscape, mergeEvents, type BirdEvent, type WindowResult } from "../lib/identify";
import { model } from "../lib/model";
import { useApp } from "../state";
import { SoundscapeBars } from "./SoundscapeBars";
import { Spectrogram } from "./Spectrogram";

interface Demo {
  file: string;
  title: string;
  note: string;
  credit?: string;
}

const MAX_LIVE_WINDOWS = 160;

export function IdentifyView() {
  const app = useApp();
  const [mode, setMode] = useState<"idle" | "listening" | "analysing">("idle");
  const [results, setResults] = useState<WindowResult[]>([]);
  const [source, setSource] = useState("");
  const [startedAt, setStartedAt] = useState<Date | null>(null);
  const [progress, setProgress] = useState(0);
  const [selected, setSelected] = useState<number | null>(null);
  const [showClean, setShowClean] = useState(true);
  const [level, setLevel] = useState(0);
  const [demos, setDemos] = useState<Demo[]>([]);
  const [history, setHistory] = useState<Detection[]>([]);
  const mic = useRef<MicHandle | null>(null);
  const audio = useRef<Float32Array | null>(null);
  const busy = useRef(false);
  const timer = useRef<number | null>(null);
  const fileInput = useRef<HTMLInputElement>(null);

  useEffect(() => {
    fetch(`${import.meta.env.BASE_URL}demo/demo.json`)
      .then((r) => (r.ok ? r.json() : { identify: [] }))
      .then((d) => setDemos(d.identify ?? []))
      .catch(() => {});
    void loadHistory();
    return () => void stopListening();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const events = useMemo(() => mergeEvents(results), [results]);
  const sc = useMemo(() => (results.length ? meanSoundscape(results.slice(-4)) : [0, 0, 0, 0]), [results]);
  // Default view: live -> newest window; file -> the window with the strongest bird call.
  const shown = selected != null
    ? results[selected]
    : mode === "listening" || results.length === 0
      ? results[results.length - 1]
      : results.reduce((a, b) => (b.soundscape[0] > a.soundscape[0] ? b : a));

  async function loadHistory() {
    const all = await db.allDetections();
    setHistory(all.sort((a, b) => b.time.localeCompare(a.time)).slice(0, 30));
  }

  async function saveEvents(evts: BirdEvent[], rs: WindowResult[], src: string, t0: Date) {
    const ctx = app.context();
    for (const e of evts) {
      await db.addDetection({
        id: uid(),
        time: new Date(t0.getTime() + e.start * 1000).toISOString(),
        source: src,
        offset: e.start,
        code: e.code,
        label: e.label,
        score: e.score,
        lat: ctx.lat,
        lon: ctx.lon,
        soundscape: meanSoundscape(e.windows.map((i) => rs[i]).filter(Boolean)),
      });
    }
    await loadHistory();
  }

  async function startListening() {
    try {
      app.refreshLocation();
      const m = await openMic();
      mic.current = m;
      audio.current = null;
      setResults([]);
      setSelected(null);
      setSource("Microphone");
      setStartedAt(new Date());
      setMode("listening");
      timer.current = window.setInterval(async () => {
        setLevel(m.level());
        const t = m.elapsed();
        if (busy.current || t < SEG_S) return;
        busy.current = true;
        try {
          const w = m.latest(SEG_S);
          const [out] = await model.run([w]);
          const [r] = analyse([out], [t - SEG_S], app.lib, app.context(), app.settings);
          setResults((rs) => [...rs, r].slice(-MAX_LIVE_WINDOWS));
        } finally {
          busy.current = false;
        }
      }, HOP_S * 1000);
    } catch (e) {
      app.toast(`Microphone unavailable: ${(e as Error).message}`);
    }
  }

  async function stopListening() {
    if (timer.current) window.clearInterval(timer.current);
    timer.current = null;
    if (mic.current) {
      audio.current = await mic.current.stop();
      mic.current = null;
    }
    setMode("idle");
  }

  useEffect(() => {
    if (mode === "idle" && source === "Microphone" && startedAt && results.length) {
      void saveEvents(events, results, "mic", startedAt);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mode]);

  async function analyseAudio(x: Float32Array, name: string) {
    setMode("analysing");
    setSource(name);
    setResults([]);
    setSelected(null);
    setProgress(0);
    audio.current = x;
    const t0 = new Date();
    setStartedAt(t0);
    try {
      const { windows, starts } = frameWindows(x);
      const all: WindowResult[] = [];
      const ctx = app.context();
      for (let i = 0; i < windows.length; i += 4) {
        const outs = await model.run(windows.slice(i, i + 4));
        all.push(...analyse(outs, starts.slice(i, i + 4), app.lib, ctx, app.settings));
        setProgress((i + outs.length) / windows.length);
        setResults([...all]);
      }
      await saveEvents(mergeEvents(all), all, name, t0);
    } catch (e) {
      app.toast(`Could not analyse ${name}: ${(e as Error).message}`);
    } finally {
      setMode("idle");
    }
  }

  async function onFile(f: File | undefined) {
    if (!f) return;
    try {
      await analyseAudio(await decodeFile(f), f.name);
    } catch (e) {
      app.toast(`Could not read ${f.name}: ${(e as Error).message}`);
    }
  }

  async function onDemo(d: Demo) {
    const blob = await (await fetch(`${import.meta.env.BASE_URL}demo/${d.file}`)).blob();
    await analyseAudio(await decodeFile(blob), d.title);
  }

  function documentEvent(e: BirdEvent) {
    let clip: Float32Array | null = null;
    if (audio.current) {
      clip = audio.current.slice(Math.floor(e.start * SR), Math.ceil(e.end * SR));
    } else if (mic.current) {
      clip = mic.current.latest(Math.min(15, e.end - e.start + 3));
    }
    if (!clip) return;
    app.sendToDocument({ audio: clip, label: `${source} @ ${fmtTime(e.start)}` });
  }

  const listening = mode === "listening";
  return (
    <section className="view">
      <div className="hero">
        <button
          className={`listen ${listening ? "on" : ""}`}
          onClick={listening ? stopListening : startListening}
          disabled={mode === "analysing"}
          aria-pressed={listening}
        >
          <span className="ring" style={{ transform: `scale(${1 + Math.min(level * 12, 0.35)})` }} />
          <span className="listen-label">{listening ? "Stop" : "Listen"}</span>
        </button>
        <div className="hero-side">
          <button className="btn" onClick={() => fileInput.current?.click()} disabled={mode !== "idle"}>
            Upload a recording
          </button>
          <input ref={fileInput} type="file" accept="audio/*" hidden onChange={(e) => onFile(e.target.files?.[0])} />
          <p className="muted small">
            {listening
              ? `Listening… analysing every ${HOP_S} s`
              : mode === "analysing"
                ? `Analysing ${source} — ${Math.round(progress * 100)}%`
                : "Runs entirely on this device. No internet needed."}
          </p>
          {app.location ? (
            <p className="muted small">
              📍 {app.location.lat.toFixed(3)}, {app.location.lon.toFixed(3)} · favouring local, in-season birds
            </p>
          ) : (
            <p className="muted small">📍 No location — range filtering is off</p>
          )}
        </div>
      </div>

      {demos.length > 0 && mode === "idle" && results.length === 0 && (
        <div className="card">
          <h3>Try a sample</h3>
          <div className="demo-list">
            {demos.map((d) => (
              <button key={d.file} className="demo" onClick={() => onDemo(d)}>
                <strong>{d.title}</strong>
                <span className="muted small">{d.note}</span>
                {d.credit && <span className="muted tiny">{d.credit}</span>}
              </button>
            ))}
          </div>
        </div>
      )}

      {results.length > 0 && (
        <>
          <div className="card">
            <div className="row between">
              <h3>{source}</h3>
              {mode === "idle" && audio.current && (
                <button className="btn small ghost" title="Run again, e.g. after adding a species"
                  onClick={() => analyseAudio(audio.current!, source)}>
                  Re-analyse
                </button>
              )}
              <label className="toggle small">
                <input type="checkbox" checked={showClean} onChange={(e) => setShowClean(e.target.checked)} />
                Show cleaned audio
              </label>
            </div>
            {shown && <Spectrogram frames={[showClean ? shown.clean : shown.logmel]} />}
            <p className="muted small">
              {shown && `Window ${fmtTime(shown.start)}–${fmtTime(shown.start + SEG_S)}`}
              {shown && shown.soundscape[1] >= 0.5 && " · engine/aircraft noise detected and turned down"}
            </p>
            <SoundscapeBars values={shown ? shown.soundscape : sc} />
          </div>

          <div className="card">
            <h3>Heard {events.length ? `(${events.length})` : ""}</h3>
            {events.length === 0 && <p className="muted">No birds detected yet.</p>}
            <ul className="events">
              {[...events].reverse().map((e) => (
                <li key={`${e.key}-${e.start}`} className={e.code ? "event" : "event unknown"}
                  onClick={() => setSelected(e.windows[0])}>
                  <div className="event-main">
                    <strong>{e.label}</strong>
                    <span className="muted small"><em>{e.sci}</em></span>
                  </div>
                  <div className="event-meta">
                    <span className="score" title="cosine similarity to the closest reference call">
                      {Math.round(Math.max(0, e.similarity) * 100)}%
                    </span>
                    <span className="muted small">
                      {fmtTime(e.start)}
                      {startedAt && ` · ${new Date(startedAt.getTime() + e.start * 1000).toLocaleTimeString()}`}
                    </span>
                    {e.noisy && <span className="badge warn">noise suppressed</span>}
                    {e.code && e.prior < 0.5 && <span className="badge">unusual here now</span>}
                  </div>
                  {!e.code && (
                    <button className="btn small" onClick={(ev) => { ev.stopPropagation(); documentEvent(e); }}>
                      Document this call
                    </button>
                  )}
                </li>
              ))}
            </ul>
          </div>
        </>
      )}

      {history.length > 0 && mode === "idle" && (
        <details className="card">
          <summary>Recent detections</summary>
          <ul className="history">
            {history.map((h) => (
              <li key={h.id}>
                <span>{h.label}</span>
                <span className="muted small">
                  {new Date(h.time).toLocaleString()} · {Math.round(h.score * 100)}%
                </span>
              </li>
            ))}
          </ul>
          <button className="btn small ghost" onClick={async () => { await db.clearDetections(); await loadHistory(); }}>
            Clear history
          </button>
        </details>
      )}
    </section>
  );
}
