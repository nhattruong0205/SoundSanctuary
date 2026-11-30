// Mirrors ml/config.py — the model graph contains the spectrogram front end,
// so the app only has to deliver 3 s of mono audio at 32 kHz.
export const SR = 32_000;
export const SEG_S = 3;
export const SAMPLES = SR * SEG_S;
export const HOP_S = 1.5; // analysis hop for files and live listening
export const EMB_DIM = 1024;
export const SOUNDSCAPE = ["bird", "anthro", "geo", "bio"] as const;
export type SoundscapeKey = (typeof SOUNDSCAPE)[number];
export const SOUNDSCAPE_LABEL: Record<SoundscapeKey, string> = {
  bird: "Birdsong",
  anthro: "Engines / aircraft",
  geo: "Wind / water / rain",
  bio: "Insects / frogs / mammals",
};
export const MODEL_BASE = `${import.meta.env.BASE_URL}models/`;
