"""Teacher pass: slice every recording into 3 s windows and run BirdNET 2.4 on them.

Produces, in data/cache/:
  windows.parquet   one row per 3 s window (split, labels, teacher confidence, …)
  teacher_emb.npy   (N, 1024) float16 BirdNET embeddings, row-aligned with windows
  audio32.i16       all audio at 32 kHz, int16, concatenated (windows index into it)
  logmel.f16        (N, 64, 299) float16 student log-mel spectrograms (training input)
  species_resolved.csv  eBird code -> BirdNET label index / names

Splits
  * 5 "novel" species are held out entirely from distillation; they are only
    used to test few-shot enrollment (Document Mode) at evaluation time.
  * Remaining species: recordings split 60/20/20 into train/val/test.
  * ESC-50: folds 1-3 train, 4 val, 5 test.
"""
import argparse
import json
import random

import numpy as np
import pandas as pd
import tensorflow as tf
from tqdm import tqdm

import torch

from audio import frame, load_audio, resample
from config import (ANTHRO_CLASSES, BIRDNET_DIR, CACHE, DATA, N_MELS, NATURAL_CLASSES, SEG_S,
                    STUDENT_SAMPLES, STUDENT_SR, TEACHER_EMB_TENSOR, TEACHER_SR, TRAIN_HOP_S)
from model import N_FRAMES, Frontend

GEO = {"rain", "sea_waves", "wind", "water_drops", "pouring_water", "thunderstorm", "crackling_fire"}
BIRD_ESC = {"chirping_birds", "crow", "hen", "rooster"}
MAX_REC_S = 30.0


class Teacher:
    def __init__(self, batch: int = 16):
        path = BIRDNET_DIR / "acoustic-models/v2.4/tf/model-fp32.tflite"
        self.it = tf.lite.Interpreter(model_path=str(path), num_threads=8,
                                      experimental_preserve_all_tensors=False)
        self.batch = batch
        self.inp = self.it.get_input_details()[0]["index"]
        self.out = self.it.get_output_details()[0]["index"]
        self.emb = next(d["index"] for d in self.it.get_tensor_details()
                        if d["name"] == TEACHER_EMB_TENSOR)
        self._size = None
        labels = (BIRDNET_DIR / "acoustic-models/v2.4/tf/labels/en_us.txt").read_text().splitlines()
        self.labels = [l.split("_")[0] for l in labels]  # scientific names
        self.common = [l.split("_", 1)[1] for l in labels]

    def resolve(self, sci: str):
        """Index of a species in BirdNET's label list. Handles eBird split names
        such as 'Vireo gilvus/swainsoni' by trying each alternative."""
        genus, rest = sci.split(" ", 1)
        for cand in [sci] + [f"{genus} {e}" for e in rest.split("/")]:
            if cand in self.labels:
                return self.labels.index(cand)
        return None

    def __call__(self, wins: np.ndarray):
        # Fixed batch size: resizing a TFLite interpreter with preserved tensors
        # reallocates everything, which is very slow. Pad the last batch instead.
        if self._size is None:
            self.it.resize_tensor_input(self.inp, [self.batch, wins.shape[1]])
            self.it.allocate_tensors()
            self._size = self.batch
        embs, probs = [], []
        for i in range(0, len(wins), self.batch):
            b = wins[i:i + self.batch].astype(np.float32)
            n = len(b)
            if n < self.batch:
                b = np.concatenate([b, np.zeros((self.batch - n, b.shape[1]), np.float32)])
            self.it.set_tensor(self.inp, b)
            self.it.invoke()
            embs.append(self.it.get_tensor(self.emb)[:n].copy())
            probs.append(1 / (1 + np.exp(-self.it.get_tensor(self.out)[:n])))
        return np.concatenate(embs), np.concatenate(probs)


def split_recordings(rec: pd.DataFrame, n_novel: int, seed: int, min_recs: int = 15) -> pd.DataFrame:
    rng = random.Random(seed)
    counts = rec.ebird_code.value_counts()
    eligible = sorted(counts[counts >= min_recs].index)
    novel = set(rng.sample(eligible, n_novel))
    rec = rec.copy()
    rec["novel"] = rec.ebird_code.isin(novel)
    rec["split"] = ""
    for code, g in rec.groupby("ebird_code"):
        idx = list(g.index)
        rng.shuffle(idx)
        n = len(idx)
        n_tr, n_va = int(round(0.6 * n)), int(round(0.2 * n))
        for i, j in enumerate(idx):
            rec.loc[j, "split"] = "train" if i < n_tr else "val" if i < n_tr + n_va else "test"
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--novel", type=int, default=10, help="species held out for few-shot tests")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--call-threshold", type=float, default=0.25)
    ap.add_argument("--min-novel-recs", type=int, default=14)
    ap.add_argument("--esc-limit", type=int, default=0, help="debug: use only N ESC-50 clips")
    args = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)

    species = pd.read_csv(DATA / "species.csv")
    teacher = Teacher()
    target_idx = {r.ebird_code: teacher.resolve(r.sci_name) for r in species.itertuples()}
    missing = [c for c, i in target_idx.items() if i is None]
    if missing:
        print("dropping species not in BirdNET's label list:", missing)
    recs = pd.read_csv(DATA / "recordings.csv")
    recs = recs[recs.ebird_code.map(lambda c: target_idx.get(c) is not None)]
    rec = split_recordings(recs, args.novel, args.seed, args.min_novel_recs)
    rec.to_csv(CACHE / "recordings_split.csv", index=False)
    species["birdnet_index"] = species.ebird_code.map(target_idx)
    species["birdnet_sci"] = species.birdnet_index.map(lambda i: teacher.labels[int(i)] if i == i else "")
    species["birdnet_common"] = species.birdnet_index.map(lambda i: teacher.common[int(i)] if i == i else "")
    species.to_csv(CACHE / "species_resolved.csv", index=False)
    # Non-bird classes in BirdNET's list (e.g. 'Engine', 'Human vocal', frogs, insects)
    # must not count as "a bird is present".
    nonbird = {"Human vocal", "Human non-vocal", "Human whistle", "Dog", "Engine", "Environmental",
               "Fireworks", "Gun", "Noise", "Power tools", "Siren"}
    bird_idx = np.array([i for i, c in enumerate(teacher.common) if c not in nonbird])
    per_rec = CACHE / "per_rec"
    per_rec.mkdir(exist_ok=True)

    # Phase 1 — teacher pass, cached per recording so runs can resume and grow.
    def teacher_pass(path, out, start_s=0.0, max_s=None):
        if out.exists():
            return True
        try:
            x48 = load_audio(path, TEACHER_SR, max_s=max_s, start_s=start_s)
        except Exception as ex:  # corrupt / unsupported file
            print("skip", path, ex)
            return False
        if len(x48) < TEACHER_SR // 2:
            return False
        wins, starts = frame(x48, TEACHER_SR, SEG_S, TRAIN_HOP_S)
        e, p = teacher(wins)
        x32 = np.clip(resample(x48, TEACHER_SR, STUDENT_SR), -1, 1)
        x32 = np.pad(x32, (0, max(0, STUDENT_SAMPLES - len(x32))))
        tmp = out.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, x32=(x32 * 32767).astype(np.int16), starts=starts + start_s,
                            emb=e.astype(np.float16), probs=p.astype(np.float16))
        tmp.rename(out)
        return True

    def crop_start(events_json):
        ev = json.loads(events_json) if isinstance(events_json, str) else []
        return max(0.0, ev[0][0] - 1.0) if ev else 0.0

    jobs = [(DATA / r.path, per_rec / f"XC{r.id}.npz", crop_start(r.detected_events), MAX_REC_S)
            for r in rec.itertuples()]
    esc = pd.read_csv(DATA / "raw/esc50/meta/esc50.csv")
    if args.esc_limit:
        esc = esc.groupby("fold").head(args.esc_limit // 5)
    jobs += [(DATA / "raw/esc50/audio" / r.filename, per_rec / f"esc_{r.filename}.npz", 0.0, None)
             for r in esc.itertuples()]
    ok = {}
    for path, out, st, mx in tqdm(jobs, desc="teacher"):
        ok[out.name] = teacher_pass(path, out, st, mx)

    # Phase 2 — assemble the training cache.
    frontend = Frontend().eval()
    mel_f = open(CACHE / "logmel.f16", "wb")
    audio_f = open(CACHE / "audio32.i16", "wb")
    rows, embs = [], []
    offset = 0

    def add(npz, meta, call_fn):
        nonlocal offset
        z = np.load(npz)
        x32, starts, probs = z["x32"], z["starts"], z["probs"].astype(np.float32)
        rel = starts - starts[0]
        offs = np.minimum(np.round(rel * STUDENT_SR).astype(int), len(x32) - STUDENT_SAMPLES)
        audio_f.write(x32.tobytes())
        w32 = np.stack([x32[o:o + STUDENT_SAMPLES] for o in offs]).astype(np.float32) / 32767
        with torch.no_grad():
            mel_f.write(frontend(torch.from_numpy(w32)).numpy().astype(np.float16).tobytes())
        for k, s0 in enumerate(starts):
            r = dict(meta)
            r["start_s"] = float(s0)
            r["audio_offset"] = offset + int(offs[k])
            r["teacher_top"] = int(probs[k].argmax())
            r["teacher_top_prob"] = float(probs[k].max())
            r.update(call_fn(probs[k]))
            rows.append(r)
        offset += len(x32)
        embs.append(z["emb"])

    for r in tqdm(list(rec.itertuples()), desc="assemble xc"):
        npz = per_rec / f"XC{r.id}.npz"
        if not ok.get(npz.name):
            continue
        ti = target_idx.get(r.ebird_code)
        ti = None if ti is None or ti != ti else int(ti)
        meta = dict(source="xc", rec_id=f"XC{r.id}", label=r.ebird_code, split=r.split,
                    novel=bool(r.novel), lat=r.lat, lon=r.lon)

        def call_fn(p, ti=ti):
            tp = float(p[ti]) if ti is not None else float("nan")
            return dict(teacher_prob=tp, bird=float(p[bird_idx].max() > 0.3 or tp > 0.2),
                        anthro=0.0, geo=0.0, bio=0.0)
        add(npz, meta, call_fn)

    for r in tqdm(list(esc.itertuples()), desc="assemble esc"):
        npz = per_rec / f"esc_{r.filename}.npz"
        if not ok.get(npz.name):
            continue
        c = r.category
        meta = dict(source="esc", rec_id=r.filename, label=c,
                    split="train" if r.fold <= 3 else "val" if r.fold == 4 else "test",
                    novel=False, lat=np.nan, lon=np.nan)
        lab = dict(teacher_prob=float("nan"), bird=float(c in BIRD_ESC),
                   anthro=float(c in ANTHRO_CLASSES), geo=float(c in GEO),
                   bio=float(c in NATURAL_CLASSES and c not in GEO))
        add(npz, meta, lambda p, lab=lab: lab)
    audio_f.close()
    mel_f.close()

    win = pd.DataFrame(rows)
    # Call windows = windows where the teacher hears the labelled species. Every
    # recording keeps at least its single most confident window.
    win["is_call"] = False
    xc = win.source == "xc"
    win.loc[xc, "is_call"] = win.loc[xc, "teacher_prob"] >= args.call_threshold
    best = win[xc].groupby("rec_id").teacher_prob.idxmax()
    win.loc[best.values, "is_call"] = True
    win.to_parquet(CACHE / "windows.parquet")
    np.save(CACHE / "teacher_emb.npy", np.concatenate(embs))
    (CACHE / "prepare_info.json").write_text(json.dumps(dict(
        n_windows=len(win), n_samples=offset, mel_shape=[N_MELS, N_FRAMES], novel=sorted(rec[rec.novel].ebird_code.unique()),
        call_threshold=args.call_threshold), indent=2))
    print(win.groupby(["source", "split"]).size())
    print("call windows:", int(win.is_call.sum()))


if __name__ == "__main__":
    main()
