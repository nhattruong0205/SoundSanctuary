"""Evaluate teacher (BirdNET embeddings) vs. the deployed int8 student.

All matching uses the app's rule: score(species) = max cosine to its exemplars.

  1. Closed set      seen species, held-out test recordings, top-1 / top-3
  2. Few-shot        enrol each novel species from k = 1/3/5 recordings, no retraining
  3. Open set        threshold calibrated on val; reject non-bird ESC-50 audio and
                     un-enrolled species on test
  4. Noise           test calls + ESC-50 engines/aircraft at 0 and 10 dB SNR;
                     ablation: student with the noise gate switched off
  5. Soundscape      AUROC of the bird / anthro / geo / bio head
  6. Efficiency      size and latency (from export_report.json)

Writes ml/artifacts/eval.json + eval.md and stores the calibrated threshold
and a summary in app/public/models/library.json.
"""
import json

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from audio import mix_at_snr, resample
from build_library import PER_REC, audio_memmap, embed, select_exemplars, session
from config import APP_PUBLIC, ARTIFACTS, CACHE, STUDENT_SAMPLES, STUDENT_SR, TEACHER_SR
from export import load_student
from model import Deployed

RNG = np.random.default_rng(0)
NOISE_N = 300


def norm(e, mean):
    e = np.asarray(e, np.float32) - mean
    return e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9)


def species_scores(q, lib_e, lib_c, codes):
    """(n_query, n_species) max cosine per species."""
    sims = q @ lib_e.T
    out = np.full((len(q), len(codes)), -1.0, np.float32)
    for j, c in enumerate(codes):
        m = lib_c == c
        if m.any():
            out[:, j] = sims[:, m].max(1)
    return out


def topk_acc(scores, truth, codes, k):
    idx = np.argsort(-scores, 1)[:, :k]
    lut = {c: i for i, c in enumerate(codes)}
    t = np.array([lut[c] for c in truth])
    return float(np.mean([t[i] in idx[i] for i in range(len(t))]))


def youden(pos, neg):
    ths = np.unique(np.concatenate([pos, neg]))
    best, tb = -1, 0.5
    for t in ths[:: max(1, len(ths) // 2000)]:
        j = (pos >= t).mean() - (neg >= t).mean()
        if j > best:
            best, tb = j, t
    return float(tb)


class Embeddings:
    """Lazily computes and caches both embedders for any window index."""

    def __init__(self, win, mean):
        self.win, self.mean = win, mean
        self.temb = np.load(CACHE / "teacher_emb.npy", mmap_mode="r")
        self.sess, self.audio = session(), audio_memmap()
        self._s, self._sc = {}, {}

    def teacher(self, idx):
        return norm(self.temb[np.asarray(idx)], self.mean)

    def student(self, idx):
        idx = np.asarray(idx)
        todo = [i for i in idx if i not in self._s]
        if todo:
            e, sc = embed(self.sess, self.audio, self.win.audio_offset.to_numpy()[todo])
            self._s.update(zip(todo, e))
            self._sc.update(zip(todo, sc))
        return np.stack([self._s[i] for i in idx]) if len(idx) else np.zeros((0, 1024), np.float32)

    def soundscape(self, idx):
        self.student(idx)
        return np.stack([self._sc[i] for i in idx])


def main():
    win = pd.read_parquet(CACHE / "windows.parquet")
    novel = set(json.loads((CACHE / "prepare_info.json").read_text())["novel"])
    student = load_student()
    mean = student.emb_mean.numpy()
    E = Embeddings(win, mean)
    xc = win[win.source == "xc"]
    calls = xc[xc.is_call]
    seen_codes = sorted(set(xc.label) - novel)
    novel_codes = sorted(novel & set(xc.label))
    all_codes = seen_codes + novel_codes
    res = {"novel_species": novel_codes, "seen_species": len(seen_codes)}

    # Library exemplars, chosen exactly like the app's built-in library
    lib_rows = pd.concat([select_exemplars(calls[(calls.split == "train") & (calls.label == c)]) for c in seen_codes])
    lib_idx = lib_rows.index.to_numpy()
    lib_c = lib_rows.label.to_numpy()
    emb = {"teacher": E.teacher, "student": E.student}

    # 1. closed set
    test_seen = calls[(calls.split == "test") & calls.label.isin(seen_codes)]
    res["closed_set"] = {"n_test_windows": len(test_seen)}
    for name, f in emb.items():
        s = species_scores(f(test_seen.index), f(lib_idx), lib_c, seen_codes)
        res["closed_set"][name] = dict(top1=topk_acc(s, test_seen.label, seen_codes, 1),
                                       top3=topk_acc(s, test_seen.label, seen_codes, 3))
    print("closed set", res["closed_set"], flush=True)

    # 2. few-shot enrolment of novel species
    nv_calls = calls[calls.label.isin(novel_codes)]
    nv_query = nv_calls[nv_calls.split.isin(["val", "test"])]
    res["few_shot"] = {"n_query_windows": len(nv_query)}
    for name, f in emb.items():
        base_e = f(lib_idx)
        q_nov, q_seen = f(nv_query.index), f(test_seen.index)
        for k in (1, 3, 5):
            accs, seen_accs = [], []
            for trial in range(5):
                add = []
                for c in novel_codes:
                    tr = nv_calls[(nv_calls.split == "train") & (nv_calls.label == c)]
                    recs = RNG.permutation(tr.rec_id.unique())[:k]
                    for r in recs:
                        add.extend(tr[tr.rec_id == r].sort_values("teacher_prob", ascending=False).index[:PER_REC])
                add = np.array(add)
                L = np.concatenate([base_e, f(add)])
                Lc = np.concatenate([lib_c, win.label.to_numpy()[add]])
                accs.append(topk_acc(species_scores(q_nov, L, Lc, all_codes), nv_query.label, all_codes, 1))
                seen_accs.append(topk_acc(species_scores(q_seen, L, Lc, all_codes), test_seen.label, all_codes, 1))
            res["few_shot"][f"{name}_k{k}"] = dict(novel_top1=float(np.mean(accs)), novel_top1_std=float(np.std(accs)),
                                                   seen_top1_after=float(np.mean(seen_accs)))
    print("few shot", res["few_shot"], flush=True)

    # 3. open set: calibrate on val, report on test
    esc = win[win.source == "esc"]
    nonbird = esc[esc.bird == 0]
    val_seen = calls[(calls.split == "val") & calls.label.isin(seen_codes)]
    res["open_set"] = {}
    for name, f in emb.items():
        L = f(lib_idx)
        best = lambda idx: species_scores(f(idx), L, lib_c, seen_codes).max(1)
        tau = youden(best(val_seen.index), best(nonbird[nonbird.split == "val"].index))
        pos = best(test_seen.index)
        neg_esc = best(nonbird[nonbird.split == "test"].index)
        neg_nov = best(nv_query.index)
        res["open_set"][name] = dict(
            threshold=tau,
            auroc_vs_nonbird=float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg_esc))], np.r_[pos, neg_esc])),
            auroc_vs_unenrolled_species=float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg_nov))], np.r_[pos, neg_nov])),
            known_bird_accept_rate=float((pos >= tau).mean()),
            nonbird_reject_rate=float((neg_esc < tau).mean()),
            unenrolled_species_reject_rate=float((neg_nov < tau).mean()),
        )
    print("open set", res["open_set"], flush=True)

    # 4. noise robustness (engines / aircraft / trains / …)
    q = test_seen.sample(min(NOISE_N, len(test_seen)), random_state=0)
    anthro = esc[(esc.anthro == 1) & (esc.split == "test")].audio_offset.to_numpy()
    audio = E.audio
    clean = np.stack([audio[o:o + STUDENT_SAMPLES].astype(np.float32) / 32767 for o in q.audio_offset])
    noise = np.stack([audio[o:o + STUDENT_SAMPLES].astype(np.float32) / 32767 for o in RNG.choice(anthro, len(q))])
    from prepare import Teacher
    teacher_net = Teacher()
    dep = Deployed(student).eval()
    L_t, L_s = E.teacher(lib_idx), E.student(lib_idx)
    res["noise"] = {"n": len(q)}

    def acc(e, L):
        return topk_acc(species_scores(e, L, lib_c, seen_codes), q.label, seen_codes, 1)

    for snr in (None, 10, 0):
        x = clean if snr is None else np.stack([mix_at_snr(c, n, snr) for c, n in zip(clean, noise)])
        key = "clean" if snr is None else f"snr_{snr}dB"
        t_e, _ = teacher_net(np.stack([resample(w, STUDENT_SR, TEACHER_SR) for w in x]))
        s_e = np.concatenate([E.sess.run(None, {"audio": x[i:i + 32]})[0] for i in range(0, len(x), 32)])
        with torch.no_grad():  # ablation: same fp32 student, noise gate forced off
            lm = student.frontend(torch.from_numpy(x))
            raw = student.encoder(lm)
            off = F.normalize(raw - student.emb_mean, dim=-1).numpy()
            on = dep(torch.from_numpy(x))[0].numpy()
        res["noise"][key] = dict(teacher=acc(norm(t_e, mean), L_t), student_int8=acc(s_e, L_s),
                                 student_fp32_gate_on=acc(on, L_s), student_fp32_gate_off=acc(off, L_s))
        print("noise", key, res["noise"][key], flush=True)

    # 5. soundscape head
    esc_test = esc[esc.split == "test"]
    sc_esc = E.soundscape(esc_test.index)
    sc_bird = E.soundscape(test_seen.index)
    res["soundscape_auroc"] = {
        "bird": float(roc_auc_score(np.r_[np.ones(len(sc_bird)), esc_test.bird.to_numpy()],
                                    np.r_[sc_bird[:, 0], sc_esc[:, 0]])),
        **{k: float(roc_auc_score(esc_test[k].to_numpy(), sc_esc[:, i]))
           for i, k in [(1, "anthro"), (2, "geo"), (3, "bio")] if esc_test[k].nunique() > 1},
    }
    print("soundscape", res["soundscape_auroc"], flush=True)

    res["efficiency"] = json.loads((ARTIFACTS / "export_report.json").read_text())
    (ARTIFACTS / "eval.json").write_text(json.dumps(res, indent=2))
    (ARTIFACTS / "eval.md").write_text(markdown(res))

    lib_path = APP_PUBLIC / "models/library.json"
    lib = json.loads(lib_path.read_text())
    st = res["open_set"]["student"]
    # Guard against a degenerate calibration (e.g. a badly trained model): keep it usable.
    lib["threshold"] = round(float(np.clip(st["threshold"], 0.3, 0.9)), 3)
    lib["eval"] = {
        "Top-1 (seen species)": res["closed_set"]["student"]["top1"],
        "Top-1 novel, 3 recordings": res["few_shot"]["student_k3"]["novel_top1"],
        "Non-bird rejected": st["nonbird_reject_rate"],
        "Top-1 @ 0 dB engine noise": res["noise"]["snr_0dB"]["student_int8"],
    }
    lib_path.write_text(json.dumps(lib))
    print(markdown(res))


def markdown(r):
    f = lambda x: f"{100 * x:.1f}%"
    cs, fs, os_, nz, ef = r["closed_set"], r["few_shot"], r["open_set"], r["noise"], r["efficiency"]
    lines = [
        "# SoundSanctuary evaluation", "",
        f"Seen species: {r['seen_species']} · novel (held-out) species: {', '.join(r['novel_species'])}", "",
        "## Closed set (held-out recordings, seen species)", "",
        "| Embedder | Top-1 | Top-3 |", "|---|---|---|",
        *[f"| {k} | {f(cs[k]['top1'])} | {f(cs[k]['top3'])} |" for k in ("teacher", "student")], "",
        "## Few-shot enrolment of novel species (no retraining)", "",
        "| Embedder | k=1 | k=3 | k=5 | seen top-1 after k=5 |", "|---|---|---|---|---|",
        *[f"| {k} | " + " | ".join(f"{f(fs[f'{k}_k{n}']['novel_top1'])} ± {100 * fs[f'{k}_k{n}']['novel_top1_std']:.1f}"
                                   for n in (1, 3, 5)) + f" | {f(fs[f'{k}_k5']['seen_top1_after'])} |"
          for k in ("teacher", "student")], "",
        "## Open set (threshold calibrated on validation split)", "",
        "| Embedder | τ | AUROC vs non-bird | AUROC vs un-enrolled species | known accepted | non-bird rejected | un-enrolled rejected |",
        "|---|---|---|---|---|---|---|",
        *[f"| {k} | {os_[k]['threshold']:.3f} | {os_[k]['auroc_vs_nonbird']:.3f} | {os_[k]['auroc_vs_unenrolled_species']:.3f} | "
          f"{f(os_[k]['known_bird_accept_rate'])} | {f(os_[k]['nonbird_reject_rate'])} | {f(os_[k]['unenrolled_species_reject_rate'])} |"
          for k in ("teacher", "student")], "",
        f"## Mechanical noise (top-1, {nz['n']} test windows)", "",
        "| Condition | BirdNET teacher | Student int8 | Student fp32, gate on | Student fp32, gate off |", "|---|---|---|---|---|",
        *[f"| {c} | {f(nz[c]['teacher'])} | {f(nz[c]['student_int8'])} | {f(nz[c]['student_fp32_gate_on'])} | {f(nz[c]['student_fp32_gate_off'])} |"
          for c in ("clean", "snr_10dB", "snr_0dB")], "",
        "## Soundscape head (AUROC)", "",
        " · ".join(f"{k}: {v:.3f}" for k, v in r["soundscape_auroc"].items()), "",
        "## Size and latency (desktop CPU, onnxruntime)", "",
        f"- Parameters: {ef['params'] / 1e6:.2f} M",
        f"- Model file: {ef['fp32_mb']:.2f} MB fp32 → **{ef['int8_mb']:.2f} MB int8** (BirdNET teacher: ~51.7 MB)",
        f"- Latency per 3 s window: {ef['latency_ms_fp32_1thread']:.1f} ms fp32 · {ef['latency_ms_int8_1thread']:.1f} ms int8 (1 thread) · "
        f"{ef['latency_ms_int8_4threads']:.1f} ms int8 (4 threads)",
        f"- int8 vs fp32 embedding cosine: {ef['cos_fp32_vs_int8']:.4f}", "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
