import { createContext, useContext } from "react";
import type { Context, Library } from "./lib/library";

export interface Settings {
  threshold: number;
  priorWeight: number;
  usePrior: boolean;
  serverUrl: string;
}

export interface Loc {
  lat: number;
  lon: number;
  accuracy: number;
  at: string;
}

export interface Handoff {
  audio: Float32Array;
  label: string;
}

export interface AppState {
  lib: Library;
  libVersion: number; // bump to re-render after library changes
  reloadLibrary: () => Promise<void>;
  settings: Settings;
  setSettings: (s: Settings) => void;
  location: Loc | null;
  locationError: string | null;
  refreshLocation: () => void;
  context: () => Context;
  toast: (msg: string) => void;
  handoff: Handoff | null;
  sendToDocument: (h: Handoff) => void;
  takeHandoff: () => Handoff | null;
  modelInfo: { loadMs: number; threads: number };
}

export const AppCtx = createContext<AppState | null>(null);
export const useApp = () => {
  const s = useContext(AppCtx);
  if (!s) throw new Error("AppCtx missing");
  return s;
};
