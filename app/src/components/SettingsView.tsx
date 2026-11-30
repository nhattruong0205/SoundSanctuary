import { Fragment, useState } from "react";
import { model } from "../lib/model";
import { sync } from "../lib/sync";
import { useApp } from "../state";

export function SettingsView() {
  const app = useApp();
  const s = app.settings;
  const [server, setServer] = useState(s.serverUrl);
  const [syncing, setSyncing] = useState(false);
  const m = app.lib.meta;
  const ev = (m.eval ?? {}) as Record<string, number | string>;

  async function doSync() {
    setSyncing(true);
    try {
      const r = await sync(server);
      await app.reloadLibrary();
      app.toast(`Synced: ${r.added} new shared species, ${r.updated} review updates`);
    } catch (e) {
      app.toast(`Sync failed: ${(e as Error).message}`);
    } finally {
      setSyncing(false);
    }
  }

  return (
    <section className="view">
      <div className="card form">
        <h3>Matching</h3>
        <label>
          Match threshold: <strong>{s.threshold.toFixed(2)}</strong>
          <input type="range" min={0.2} max={0.95} step={0.01} value={s.threshold}
            onChange={(e) => app.setSettings({ ...s, threshold: Number(e.target.value) })} />
          <span className="muted small">
            Below this cosine similarity a call is reported as "unknown". Calibrated default: {m.threshold.toFixed(2)}.
          </span>
        </label>
        <label className="toggle">
          <input type="checkbox" checked={s.usePrior} onChange={(e) => app.setSettings({ ...s, usePrior: e.target.checked })} />
          Favour birds that are expected here at this time of year
        </label>
        <label>
          Range penalty: <strong>{s.priorWeight.toFixed(2)}</strong>
          <input type="range" min={0} max={0.3} step={0.01} value={s.priorWeight} disabled={!s.usePrior}
            onChange={(e) => app.setSettings({ ...s, priorWeight: Number(e.target.value) })} />
        </label>
        <button className="btn small ghost" onClick={() => app.setSettings({ ...s, threshold: m.threshold, priorWeight: m.priorWeight, usePrior: true })}>
          Reset to defaults
        </button>
      </div>

      <div className="card form">
        <h3>Location</h3>
        <p className="small">
          {app.location
            ? `${app.location.lat.toFixed(4)}, ${app.location.lon.toFixed(4)} (±${Math.round(app.location.accuracy)} m)`
            : app.locationError ?? "Unknown"}
        </p>
        <button className="btn small" onClick={app.refreshLocation}>Update location</button>
      </div>

      <div className="card form">
        <h3>Shared library (optional)</h3>
        <p className="muted small">
          Species you document can be sent to a review server. Once an editor approves them, everyone who syncs gets
          them. Leave this empty to stay fully offline.
        </p>
        <label>Server URL<input value={server} placeholder="http://192.168.1.20:8000" onChange={(e) => setServer(e.target.value)} /></label>
        <div className="row gap">
          <button className="btn small" onClick={() => app.setSettings({ ...s, serverUrl: server.trim() })}>Save</button>
          <button className="btn small" disabled={!server.trim() || syncing} onClick={doSync}>{syncing ? "Syncing…" : "Sync now"}</button>
        </div>
      </div>

      <div className="card">
        <h3>On-device model</h3>
        <dl className="facts">
          <dt>Model</dt><dd>{m.model.file} · {(m.model.sizeBytes / 1e6).toFixed(2)} MB · {m.model.quantization}</dd>
          <dt>Load time</dt><dd>{Math.round(app.modelInfo.loadMs)} ms</dd>
          <dt>Inference</dt><dd>{model.lastMsPerWindow ? `${model.lastMsPerWindow.toFixed(0)} ms per 3 s window` : "run something first"} · {app.modelInfo.threads} thread(s)</dd>
          <dt>Library</dt><dd>{app.lib.species.length} species · version {m.version}</dd>
          {Object.entries(ev).map(([k, v]) => (
            <Fragment key={k}><dt>{k}</dt><dd>{typeof v === "number" ? v.toFixed(3) : v}</dd></Fragment>
          ))}
        </dl>
      </div>
    </section>
  );
}
