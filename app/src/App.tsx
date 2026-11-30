import { useCallback, useEffect, useRef, useState } from "react";
import { DocumentView } from "./components/DocumentView";
import { IdentifyView } from "./components/IdentifyView";
import { LibraryView } from "./components/LibraryView";
import { SettingsView } from "./components/SettingsView";
import { db } from "./lib/db";
import { Library } from "./lib/library";
import { model } from "./lib/model";
import { AppCtx, type AppState, type Handoff, type Loc, type Settings } from "./state";

type Tab = "identify" | "document" | "library" | "settings";
const TABS: { id: Tab; label: string; icon: string }[] = [
  { id: "identify", label: "Identify", icon: "◉" },
  { id: "document", label: "Document", icon: "✚" },
  { id: "library", label: "Library", icon: "❦" },
  { id: "settings", label: "Settings", icon: "⚙" },
];

export default function App() {
  const [lib, setLib] = useState<Library | null>(null);
  const [libVersion, setLibVersion] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [settings, setSettingsState] = useState<Settings | null>(null);
  const [modelInfo, setModelInfo] = useState({ loadMs: 0, threads: 1 });
  const [tab, setTab] = useState<Tab>("identify");
  const [location, setLocation] = useState<Loc | null>(null);
  const [locationError, setLocationError] = useState<string | null>(null);
  const [toastMsg, setToastMsg] = useState<string | null>(null);
  const handoff = useRef<Handoff | null>(null);
  const toastTimer = useRef<number>();

  useEffect(() => {
    (async () => {
      try {
        const l = await Library.load();
        const info = await model.load(l.meta.model.file);
        const saved = await db.get<Settings>("settings");
        setSettingsState({
          threshold: l.meta.threshold,
          priorWeight: l.meta.priorWeight,
          usePrior: true,
          serverUrl: "",
          ...saved,
        });
        const loc = await db.get<Loc>("location");
        if (loc) setLocation(loc);
        setModelInfo(info);
        setLib(l);
      } catch (e) {
        setError(String(e));
      }
    })();
  }, []);

  const refreshLocation = useCallback(() => {
    if (!("geolocation" in navigator)) {
      setLocationError("Location is not available on this device");
      return;
    }
    navigator.geolocation.getCurrentPosition(
      (p) => {
        const l = { lat: p.coords.latitude, lon: p.coords.longitude, accuracy: p.coords.accuracy, at: new Date().toISOString() };
        setLocation(l);
        setLocationError(null);
        void db.set("location", l);
      },
      (e) => setLocationError(e.message || "Location permission denied"),
      { enableHighAccuracy: false, timeout: 15000, maximumAge: 10 * 60 * 1000 },
    );
  }, []);

  useEffect(() => {
    if (lib) refreshLocation();
  }, [lib, refreshLocation]);

  if (error) {
    return (
      <div className="splash">
        <h1>SoundSanctuary</h1>
        <p className="error">Could not start: {error}</p>
        <p className="muted small">The model files are produced by the ML pipeline (see README → "Build the model").</p>
      </div>
    );
  }
  if (!lib || !settings) {
    return (
      <div className="splash">
        <h1>SoundSanctuary</h1>
        <div className="spinner" />
        <p className="muted">Loading the on-device model…</p>
      </div>
    );
  }

  const state: AppState = {
    lib,
    libVersion,
    reloadLibrary: async () => {
      await lib.refreshUser();
      setLibVersion((v) => v + 1);
    },
    settings,
    setSettings: (s) => {
      setSettingsState(s);
      void db.set("settings", s);
    },
    location,
    locationError,
    refreshLocation,
    context: () => ({ lat: location?.lat ?? null, lon: location?.lon ?? null, date: new Date() }),
    toast: (msg) => {
      setToastMsg(msg);
      window.clearTimeout(toastTimer.current);
      toastTimer.current = window.setTimeout(() => setToastMsg(null), 4500);
    },
    handoff: handoff.current,
    sendToDocument: (h) => {
      handoff.current = h;
      setTab("document");
    },
    takeHandoff: () => {
      const h = handoff.current;
      handoff.current = null;
      return h;
    },
    modelInfo,
  };

  return (
    <AppCtx.Provider value={state}>
      <header className="topbar">
        <span className="brand">SoundSanctuary</span>
        <span className="muted small">{lib.species.length} species · offline</span>
      </header>
      <main>
        {tab === "identify" && <IdentifyView />}
        {tab === "document" && <DocumentView onSaved={() => setTab("library")} />}
        {tab === "library" && <LibraryView />}
        {tab === "settings" && <SettingsView />}
      </main>
      <nav className="tabs">
        {TABS.map((t) => (
          <button key={t.id} className={tab === t.id ? "active" : ""} onClick={() => setTab(t.id)}>
            <span className="tab-icon" aria-hidden>{t.icon}</span>
            {t.label}
          </button>
        ))}
      </nav>
      {toastMsg && <div className="toast" role="status">{toastMsg}</div>}
    </AppCtx.Provider>
  );
}
