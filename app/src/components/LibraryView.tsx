import { useEffect, useMemo, useState } from "react";
import { db, type UserSpecies } from "../lib/db";
import { submit } from "../lib/sync";
import { useApp } from "../state";

const SOURCE_LABEL = { builtin: "Built-in", user: "Documented by you", shared: "Shared (reviewed)" } as const;

export function LibraryView() {
  const app = useApp();
  const [q, setQ] = useState("");
  const [user, setUser] = useState<UserSpecies[]>([]);
  const [busy, setBusy] = useState<string | null>(null);

  useEffect(() => {
    void db.allSpecies().then(setUser);
  }, [app.libVersion]);

  const groups = useMemo(() => {
    const needle = q.trim().toLowerCase();
    const list = app.lib.species.filter((s) => !needle || `${s.common} ${s.sci}`.toLowerCase().includes(needle));
    return (["user", "shared", "builtin"] as const).map((src) => ({
      src,
      items: list.filter((s) => s.source === src).sort((a, b) => a.common.localeCompare(b.common)),
    }));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [q, app.libVersion]);

  const rejected = user.filter((u) => u.status === "rejected");

  async function remove(code: string) {
    const sp = user.find((u) => u.code === code);
    if (!sp || !confirm(`Delete ${sp.common} and its recordings from this device?`)) return;
    for (const id of new Set(sp.exemplars.map((e) => e.clipId).filter(Boolean))) await db.deleteBlob(id);
    if (sp.photoId) await db.deleteBlob(sp.photoId);
    await db.deleteSpecies(code);
    await app.reloadLibrary();
  }

  async function send(code: string) {
    const sp = user.find((u) => u.code === code);
    if (!sp) return;
    setBusy(code);
    try {
      await submit(app.settings.serverUrl, sp);
      app.toast(`${sp.common} submitted for review`);
      await app.reloadLibrary();
    } catch (e) {
      app.toast(`Submission failed: ${(e as Error).message}`);
    } finally {
      setBusy(null);
    }
  }

  return (
    <section className="view">
      <input className="search" placeholder="Search species…" value={q} onChange={(e) => setQ(e.target.value)} />
      {groups.map(({ src, items }) =>
        items.length === 0 ? null : (
          <div key={src} className="card">
            <h3>{SOURCE_LABEL[src]} <span className="muted small">({items.length})</span></h3>
            <ul className="species">
              {items.map((s) => {
                const u = user.find((x) => x.code === s.code);
                return (
                  <li key={s.code}>
                    <details>
                      <summary>
                        <span>
                          <strong>{s.common}</strong> <em className="muted small">{s.sci}</em>
                        </span>
                        <span className="row gap-s">
                          {s.status && s.source === "user" && <span className={`badge status-${s.status}`}>{s.status}</span>}
                          <span className="muted small">{s.vectors.length} refs</span>
                        </span>
                      </summary>
                      {s.family && <p className="muted small">{s.family}</p>}
                      {u?.notes && <p className="small">{u.notes}</p>}
                      {u?.reviewNote && <p className="small">Reviewer: {u.reviewNote}</p>}
                      {u && <UserMedia sp={u} />}
                      {s.credits.length > 0 && (
                        <p className="muted tiny">Reference recordings (xeno-canto): {s.credits.join("; ")}</p>
                      )}
                      {u && s.source === "user" && (
                        <div className="row gap">
                          {app.settings.serverUrl && (u.status === "local" || u.status === "rejected") && (
                            <button className="btn small" disabled={busy === s.code} onClick={() => send(s.code)}>
                              Submit for review
                            </button>
                          )}
                          <button className="btn small ghost danger-text" onClick={() => remove(s.code)}>Delete</button>
                        </div>
                      )}
                      {u && s.source === "shared" && (
                        <button className="btn small ghost danger-text" onClick={() => remove(s.code)}>Remove from device</button>
                      )}
                    </details>
                  </li>
                );
              })}
            </ul>
          </div>
        ),
      )}
      {rejected.length > 0 && (
        <div className="card">
          <h3>Not accepted by reviewers</h3>
          <ul className="species">
            {rejected.map((r) => (
              <li key={r.code} className="row between">
                <span>{r.common} <span className="muted small">{r.reviewNote}</span></span>
                <button className="btn small ghost danger-text" onClick={() => remove(r.code)}>Delete</button>
              </li>
            ))}
          </ul>
        </div>
      )}
    </section>
  );
}

function UserMedia({ sp }: { sp: UserSpecies }) {
  const [urls, setUrls] = useState<{ photo?: string; clips: string[] }>({ clips: [] });
  useEffect(() => {
    let alive = true;
    const made: string[] = [];
    (async () => {
      const photoBlob = sp.photoId ? await db.getBlob(sp.photoId) : undefined;
      const clips: string[] = [];
      for (const id of new Set(sp.exemplars.map((e) => e.clipId).filter(Boolean))) {
        const b = await db.getBlob(id);
        if (b) clips.push(URL.createObjectURL(b));
      }
      const photo = photoBlob ? URL.createObjectURL(photoBlob) : undefined;
      made.push(...clips, ...(photo ? [photo] : []));
      if (alive) setUrls({ photo, clips });
    })();
    return () => {
      alive = false;
      made.forEach(URL.revokeObjectURL);
    };
  }, [sp]);
  return (
    <div className="media">
      {urls.photo && <img className="thumb" src={urls.photo} alt={sp.common} />}
      {urls.clips.map((u) => <audio key={u} controls src={u} preload="none" />)}
    </div>
  );
}
