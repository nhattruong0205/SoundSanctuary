"""Knowledge distillation: train the student to reproduce BirdNET's embeddings.

Noise-aware distillation: bird windows are mixed with ESC-50 noise (engines,
aircraft, wind, rain, insects…) at random SNR, but the target stays the
teacher's embedding of the *clean* window, so the student learns to ignore the
noise. The soundscape head is trained at the same time on what was mixed in.

Mixing is done in the log-mel domain (power addition, phase ignored), so the
DFT front end never runs during training.

Labels are never used for the embedding loss: species identity comes only from
the teacher. The 5 "novel" species are excluded entirely.
"""
import argparse
import json
import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from config import ARTIFACTS, CACHE
from model import SOUNDSCAPE, Student, count_params

LN10 = math.log(10.0)


class Data:
    def __init__(self):
        info = json.loads((CACHE / "prepare_info.json").read_text())
        self.win = pd.read_parquet(CACHE / "windows.parquet")
        self.temb = np.load(CACHE / "teacher_emb.npy", mmap_mode="r")
        m, t = info["mel_shape"]
        self.mel = np.memmap(CACHE / "logmel.f16", dtype=np.float16, mode="r",
                             shape=(len(self.win), m, t))
        self.labels = self.win[SOUNDSCAPE].to_numpy(np.float32)
        w = self.win
        xc_tr = (w.source == "xc") & (w.split == "train") & ~w.novel
        esc_tr = (w.source == "esc") & (w.split == "train")
        self.xc_train = np.flatnonzero(xc_tr)
        self.esc_train = np.flatnonzero(esc_tr)
        self.noise_pool = np.flatnonzero(esc_tr & (w[["anthro", "geo", "bio"]].sum(1) > 0))
        val = ((w.source == "xc") & (w.split == "val") & ~w.novel & w.is_call) | \
              ((w.source == "esc") & (w.split == "val"))
        self.val = np.flatnonzero(val)
        train_all = np.concatenate([self.xc_train, self.esc_train])
        self.emb_mean = np.asarray(self.temb[train_all], dtype=np.float32).mean(0)
        # Teacher prototypes per (seen) species, used for a cheap retrieval check.
        calls = w.index[xc_tr & w.is_call].to_numpy()
        t = self._centre(self.temb[calls])
        codes = w.label.to_numpy()[calls]
        self.proto_codes = sorted(set(codes))
        self.protos = np.stack([F.normalize(torch.from_numpy(t[codes == c].mean(0)), dim=0).numpy()
                                for c in self.proto_codes])

    def _centre(self, e):
        return F.normalize(torch.from_numpy(np.asarray(e, np.float32) - self.emb_mean), dim=-1).numpy()

    def batch(self, idx, rng, augment):
        lm = self.mel[np.sort(idx)].astype(np.float32)
        order = np.argsort(np.argsort(idx))  # undo the sort used for faster memmap reads
        lm = lm[order]
        lab = self.labels[idx].copy()
        if augment:
            for i, j in enumerate(idx):
                if self.win.source.iat[j] == "xc" and rng.random() < 0.5:
                    n = rng.choice(self.noise_pool)
                    noise = self.mel[n].astype(np.float32)
                    snr = rng.uniform(-5, 15)
                    g = _logsumexp(lm[i]) - _logsumexp(noise) - snr * LN10 / 10
                    lm[i] = np.logaddexp(lm[i], noise + g)
                    lab[i] = np.maximum(lab[i], self.labels[n])
            lm += rng.uniform(-LN10, LN10, size=(len(idx), 1, 1)).astype(np.float32)  # ±10 dB
        t = torch.from_numpy(np.asarray(self.temb[idx], np.float32))
        return torch.from_numpy(lm), t, torch.from_numpy(lab)


def _logsumexp(a):
    m = a.max()
    return m + np.log(np.exp(a - m).sum())


def evaluate(model, data, bs=128):
    model.eval()
    cos, hits, n_hits = [], 0, 0
    mean = torch.from_numpy(data.emb_mean)
    protos = torch.from_numpy(data.protos)
    with torch.no_grad():
        for i in range(0, len(data.val), bs):
            idx = data.val[i:i + bs]
            lm, t, _ = data.batch(idx, None, augment=False)
            e = model.from_logmel(lm)[0]
            cos.append(F.cosine_similarity(e, t).numpy())
            sel = (data.win.source.to_numpy()[idx] == "xc")
            if sel.any():
                pred = (F.normalize(e[sel] - mean, dim=-1) @ protos.T).argmax(1).numpy()
                truth = data.win.label.to_numpy()[idx][sel]
                hits += int(sum(data.proto_codes[p] == y for p, y in zip(pred, truth)))
                n_hits += int(sel.sum())
    model.train()
    return float(np.concatenate(cos).mean()), hits / max(1, n_hits)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--per-epoch", type=int, default=6000, help="windows sampled per epoch")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--width", type=float, default=0.75)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_flush_denormal(True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    data = Data()
    model = Student(width=args.width)
    model.emb_mean.copy_(torch.from_numpy(data.emb_mean))
    print(f"student: {count_params(model) / 1e6:.2f}M params | train xc={len(data.xc_train)} "
          f"esc={len(data.esc_train)} | val={len(data.val)}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * (args.per_epoch // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps, pct_start=0.1)
    history, best = [], -1.0
    for ep in range(args.epochs):
        t0, losses = time.time(), []
        n_xc = int(args.per_epoch * 0.75)
        idx = np.concatenate([rng.choice(data.xc_train, n_xc),
                              rng.choice(data.esc_train, args.per_epoch - n_xc)])
        rng.shuffle(idx)
        for b in range(args.per_epoch // args.batch):
            lm, t, lab = data.batch(idx[b * args.batch:(b + 1) * args.batch], rng, augment=True)
            emb, sc, _, _ = model.from_logmel(lm)
            l_emb = (1 - F.cosine_similarity(emb, t)).mean()
            l_sc = F.binary_cross_entropy_with_logits(sc, lab)
            loss = l_emb + 0.5 * l_sc
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            losses.append((l_emb.item(), l_sc.item()))
        val_cos, val_acc = evaluate(model, data)
        le, ls = np.mean(losses, 0)
        history.append(dict(epoch=ep + 1, loss_emb=le, loss_soundscape=ls, val_cos=val_cos,
                            val_proto_acc=val_acc, seconds=time.time() - t0))
        print(json.dumps(history[-1]), flush=True)
        if val_cos > best:
            best = val_cos
            torch.save(dict(state=model.state_dict(), width=args.width, history=history),
                       ARTIFACTS / "student.pt")
    (ARTIFACTS / "train_history.json").write_text(json.dumps(history, indent=2))
    print("best val cosine to teacher:", best)


if __name__ == "__main__":
    main()
