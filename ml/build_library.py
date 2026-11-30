"""Build the app's built-in reference library and demo clips.

  app/public/models/library.json    species + int8 reference embeddings (+ attribution)
  app/public/models/geo_priors.bin  BirdNET range model on a 5° grid x 12 months (uint8)
  app/public/demo/                  short clips for trying the app (incl. a held-out
                                    "novel" species to enrol via Document Mode)

The 5 novel species are deliberately NOT in the built-in library.
"""
import base64
import json
from datetime import date

import numpy as np
import onnxruntime as ort
import pandas as pd
import soundfile as sf
import tensorflow as tf

from audio import load_audio, mix_at_snr
from config import (APP_PUBLIC, ARTIFACTS, BIRDNET_DIR, CACHE, DATA, STUDENT_SAMPLES, STUDENT_SR)

MAX_EXEMPLARS = 24
PER_REC = 4
GEO_STEP = 5.0


def session(path=ARTIFACTS / "sanctuary_int8.onnx", threads=4):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def audio_memmap():
    return np.memmap(CACHE / "audio32.i16", dtype=np.int16, mode="r")


def embed(sess, audio, offsets, batch=32, wave_fn=None) -> tuple[np.ndarray, np.ndarray]:
    """Run the deployed model on windows starting at `offsets` (32 kHz samples)."""
    embs, scs = [], []
    offsets = list(offsets)
    for i in range(0, len(offsets), batch):
        x = np.stack([audio[o:o + STUDENT_SAMPLES].astype(np.float32) / 32767 for o in offsets[i:i + batch]])
        if wave_fn is not None:
            x = np.stack([wave_fn(w, i + k) for k, w in enumerate(x)])
        e, sc, _, _ = sess.run(None, {"audio": x})
        embs.append(e)
        scs.append(sc)
    if not embs:
        return np.zeros((0, 1024), np.float32), np.zeros((0, 4), np.float32)
    return np.concatenate(embs), np.concatenate(scs)


def select_exemplars(calls: pd.DataFrame, k=MAX_EXEMPLARS, per_rec=PER_REC) -> pd.DataFrame:
    """Best call windows, spread across recordings (round-robin) so one recording can't dominate."""
    picked = []
    groups = [g.sort_values("teacher_prob", ascending=False).head(per_rec) for _, g in calls.groupby("rec_id")]
    groups.sort(key=lambda g: -g.teacher_prob.iloc[0])
    for rank in range(per_rec):
        for g in groups:
            if rank < len(g):
                picked.append(g.iloc[rank])
            if len(picked) >= k:
                return pd.DataFrame(picked)
    return pd.DataFrame(picked)


def to_b64(v: np.ndarray) -> str:
    return base64.b64encode(np.clip(np.round(v * 127), -127, 127).astype(np.int8).tobytes()).decode()


def geo_grid(species: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    it = tf.lite.Interpreter(model_path=str(BIRDNET_DIR / "geo-models/v2.4/tf/model-fp32.tflite"))
    inp, out = it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]
    lats = np.arange(-90 + GEO_STEP / 2, 90, GEO_STEP)
    lons = np.arange(-180 + GEO_STEP / 2, 180, GEO_STEP)
    la, lo = np.meshgrid(lats, lons, indexing="ij")
    cells = np.stack([la.ravel(), lo.ravel()], 1).astype(np.float32)
    idx = species.birdnet_index.astype(int).to_numpy()
    grid = np.zeros((len(species), 12, len(lats), len(lons)), np.uint8)
    it.resize_tensor_input(inp, [len(cells), 3])
    it.allocate_tensors()
    for m in range(12):
        week = 4 * m + 2.5  # BirdNET weeks: 48 per year, 4 per month
        x = np.concatenate([cells, np.full((len(cells), 1), week, np.float32)], 1)
        it.set_tensor(inp, x)
        it.invoke()
        p = it.get_tensor(out)[:, idx]  # (cells, species)
        grid[:, m] = np.round(np.clip(p.T, 0, 1) * 255).reshape(len(species), len(lats), len(lons))
    meta = dict(lat0=-90.0, lon0=-180.0, step=GEO_STEP, nlat=len(lats), nlon=len(lons), months=12)
    return grid, meta


def write_clip(path, x):
    sf.write(path, np.clip(x, -1, 1), STUDENT_SR, subtype="PCM_16")


def excerpt(rec_path, center_s, length_s=12.0):
    x = load_audio(DATA / rec_path, STUDENT_SR, max_s=None)
    s = int(max(0, center_s - length_s / 2) * STUDENT_SR)
    return x[s:s + int(length_s * STUDENT_SR)]


def make_demos(win, recs, species, out):
    out.mkdir(parents=True, exist_ok=True)
    names = species.set_index("ebird_code")
    rec_path = recs.set_index(recs.id.map(lambda i: f"XC{i}")).path
    meta = recs.set_index(recs.id.map(lambda i: f"XC{i}"))
    credit = lambda rid: (f"{rid} by {meta.loc[rid, 'recordist']}, xeno-canto.org, "
                          f"CC {meta.loc[rid, 'license'].split('licenses/')[-1].strip('/').upper()}")
    ESC = "ESC-50 (K. Piczak), Freesound clips, CC BY-NC 3.0"
    rng = np.random.default_rng(3)
    esc = pd.read_csv(DATA / "raw/esc50/meta/esc50.csv")
    esc_test = esc[esc.fold == 5]
    demos = []

    def best_call(df):
        r = df.sort_values("teacher_prob", ascending=False).iloc[0]
        return r, excerpt(rec_path[r.rec_id], r.start_s + 1.5)

    seen_test = win[(win.source == "xc") & (win.split == "test") & ~win.novel & win.is_call]
    available = set(seen_test.label)
    preferred = [c for c in ["amerob", "daejun", "norcar", "blujay", "mouchi", "carwre", "sonspa"] if c in available]
    others = list(seen_test.groupby("label").teacher_prob.max().sort_values(ascending=False).index)
    picks = (preferred + [c for c in others if c not in preferred])[:3]
    mix_code = picks[1] if len(picks) > 1 else picks[0]
    for code in picks:
        r, x = best_call(seen_test[seen_test.label == code])
        f = f"{code}.wav"
        write_clip(out / f, x)
        demos.append(dict(file=f, title=names.loc[code, "birdnet_common"], credit=credit(r.rec_id),
                          note="Held-out recording (not used to build the library)"))

    # bird + aircraft / engine at 0 dB
    if picks:
        r, bird = best_call(seen_test[seen_test.label == mix_code])
        noise_row = esc_test[esc_test.category.isin(["airplane", "engine"])].sample(1, random_state=1).iloc[0]
        noise = load_audio(DATA / "raw/esc50/audio" / noise_row.filename, STUDENT_SR)
        noise = np.tile(noise, int(np.ceil(len(bird) / len(noise))))[:len(bird)]
        write_clip(out / "bird_plus_engine.wav", mix_at_snr(bird, noise, 0.0))
        demos.append(dict(file="bird_plus_engine.wav",
                          title=f"{names.loc[mix_code, 'birdnet_common']} + {noise_row.category} noise",
                          credit=f"{credit(r.rec_id)}; {ESC}",
                          note="Mixed at 0 dB SNR. Toggle 'cleaned audio' to see the noise gate"))

    for cat in ["rain", "crickets"]:
        row = esc_test[esc_test.category == cat].iloc[0]
        write_clip(out / f"{cat}.wav", load_audio(DATA / "raw/esc50/audio" / row.filename, STUDENT_SR))
        demos.append(dict(file=f"{cat}.wav", title=f"{cat.capitalize()} only", credit=ESC,
                          note="No bird: should report the soundscape and no species"))

    # Novel species: enrolment clips + a held-out test clip
    novel = win[(win.source == "xc") & win.novel & win.is_call]
    code = sorted(novel.label.unique(), key=lambda c: -novel[novel.label == c].rec_id.nunique())[0]
    nv = novel[novel.label == code]
    common = names.loc[code, "birdnet_common"]
    enroll_files, enroll_credits = [], []
    for i, rec in enumerate(nv[nv.split == "train"].rec_id.unique()[:3]):
        _, x = best_call(nv[nv.rec_id == rec])
        f = f"enroll_{code}_{i + 1}.wav"
        write_clip(out / f, x)
        enroll_files.append(f)
        enroll_credits.append(credit(rec))
    test_rec = nv[nv.split == "test"]
    r, x = best_call(test_rec if len(test_rec) else nv[nv.split == "val"])
    write_clip(out / f"novel_{code}.wav", x)
    demos.insert(0, dict(file=f"novel_{code}.wav", title=f"Mystery bird ({common})", credit=credit(r.rec_id),
                         note="Not in the built-in library: should come back 'unknown'. Document it, then re-analyse"))
    (out / "demo.json").write_text(json.dumps(dict(
        identify=demos,
        enroll=dict(common=common, sci=names.loc[code, "birdnet_sci"], files=enroll_files,
                    credits=enroll_credits)), indent=2))
    return code


def main():
    win = pd.read_parquet(CACHE / "windows.parquet")
    species = pd.read_csv(CACHE / "species_resolved.csv").dropna(subset=["birdnet_index"])
    recs = pd.read_csv(CACHE / "recordings_split.csv")
    rec_meta = recs.assign(rec_id=recs.id.map(lambda i: f"XC{i}")).set_index("rec_id")
    novel = set(json.loads((CACHE / "prepare_info.json").read_text())["novel"])
    calls = win[(win.source == "xc") & (win.split == "train") & win.is_call]
    builtin = species[~species.ebird_code.isin(novel) & species.ebird_code.isin(set(calls.label))]
    builtin = builtin.sort_values("birdnet_common")

    sess, audio = session(), audio_memmap()
    entries = []
    for sp in builtin.itertuples():
        ex = select_exemplars(calls[calls.label == sp.ebird_code])
        embs, _ = embed(sess, audio, ex.audio_offset)
        entries.append(dict(
            code=sp.ebird_code, common=sp.birdnet_common, sci=sp.birdnet_sci, family=sp.family,
            exemplars=[dict(e=to_b64(e), rec=r.rec_id, recordist=rec_meta.loc[r.rec_id, "recordist"],
                            license="CC " + rec_meta.loc[r.rec_id, "license"].split("licenses/")[-1].strip("/").upper(),
                            lat=None if pd.isna(r.lat) else round(float(r.lat), 3),
                            lon=None if pd.isna(r.lon) else round(float(r.lon), 3))
                       for e, r in zip(embs, ex.itertuples())]))
        print(f"{sp.birdnet_common:32s} {len(ex):3d} exemplars")

    grid, gmeta = geo_grid(builtin)
    dst = APP_PUBLIC / "models"
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "geo_priors.bin").write_bytes(grid.tobytes())
    model_path = dst / "sanctuary.onnx"
    prev = json.loads((dst / "library.json").read_text()) if (dst / "library.json").exists() else {}
    lib = dict(
        version=date.today().isoformat(),
        model=dict(file="sanctuary.onnx", sizeBytes=model_path.stat().st_size, quantization="int8 (static, per-channel)"),
        threshold=prev.get("threshold", 0.5),
        priorWeight=prev.get("priorWeight", 0.1),
        eval=prev.get("eval", {}),
        geo=dict(file="geo_priors.bin", species=list(builtin.ebird_code), **gmeta),
        species=entries,
    )
    (dst / "library.json").write_text(json.dumps(lib))
    code = make_demos(win, recs, species, APP_PUBLIC / "demo")
    print(f"library: {len(entries)} species, {sum(len(e['exemplars']) for e in entries)} exemplars; "
          f"geo grid {grid.nbytes / 1e3:.0f} kB; demo novel species = {code}")


if __name__ == "__main__":
    main()
