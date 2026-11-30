"""SoundSanctuary student network.

One graph, raw audio in, everything the app needs out:

    waveform (B, 96000 @ 32 kHz)
      -> Frontend      fixed DFT-as-conv + mel filterbank -> log-mel (B, 64, T)
      -> SoundscapeHead tiny CNN -> [bird, anthro, geo, bio] probabilities
      -> NoiseGate     spectral gating whose strength = P(anthropogenic)
                       (engines/aircraft get turned down, wind/water/insects do not)
      -> Encoder       MobileNetV2-style CNN -> 1024-d embedding (distilled from BirdNET)

The front end is built from plain Conv1d/MatMul ops (no STFT op) so it exports
to ONNX/TFLite identically and runs anywhere.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import EMB_DIM, FMAX, FMIN, HOP, N_FFT, N_MELS, STUDENT_SAMPLES, STUDENT_SR

SOUNDSCAPE = ["bird", "anthro", "geo", "bio"]
N_FRAMES = (STUDENT_SAMPLES - N_FFT) // HOP + 1


def mel_filterbank(sr=STUDENT_SR, n_fft=N_FFT, n_mels=N_MELS, fmin=FMIN, fmax=FMAX) -> np.ndarray:
    """HTK-style triangular filters, shape (n_mels, n_fft//2+1). Mirrored in the app."""
    hz2mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)
    mel2hz = lambda m: 700.0 * (10 ** (m / 2595.0) - 1.0)
    freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)
    pts = mel2hz(np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2))
    fb = np.zeros((n_mels, len(freqs)), dtype=np.float32)
    for i in range(n_mels):
        lo, c, hi = pts[i], pts[i + 1], pts[i + 2]
        up = (freqs - lo) / (c - lo)
        down = (hi - freqs) / (hi - c)
        fb[i] = np.maximum(0, np.minimum(up, down))
    return fb


class Frontend(nn.Module):
    def __init__(self):
        super().__init__()
        nb = N_FFT // 2 + 1
        t = np.arange(N_FFT)
        k = np.arange(nb)[:, None]
        win = 0.5 - 0.5 * np.cos(2 * np.pi * t / N_FFT)  # periodic Hann
        ang = 2 * np.pi * k * t / N_FFT
        basis = np.concatenate([np.cos(ang) * win, -np.sin(ang) * win]).astype(np.float32)
        self.register_buffer("dft", torch.from_numpy(basis)[:, None, :])  # (2nb, 1, N_FFT)
        self.register_buffer("mel", torch.from_numpy(mel_filterbank()))   # (M, nb)
        self.nb = nb

    def forward(self, wav):  # (B, S)
        spec = F.conv1d(wav[:, None, :], self.dft, stride=HOP)  # (B, 2nb, T)
        re, im = spec[:, :self.nb], spec[:, self.nb:]
        power = re * re + im * im
        return torch.log(torch.matmul(self.mel, power) + 1e-6)  # (B, M, T)


class NoiseGate(nn.Module):
    """Per-band spectral gate. Noise floor = mean of the quietest 20 % of frames."""

    def __init__(self, quantile=0.2, margin=1.5, slope=3.0, max_atten=3.0):
        super().__init__()
        self.k = max(1, int(N_FRAMES * quantile))
        self.margin, self.slope, self.min_log = margin, slope, -max_atten

    def forward(self, logmel, strength):  # strength: (B,) in [0, 1]
        floor = torch.topk(logmel, self.k, dim=-1, largest=False).values.mean(-1, keepdim=True)
        mask = torch.sigmoid((logmel - floor - self.margin) * self.slope)
        atten = torch.clamp(torch.log(mask + 1e-6), min=self.min_log)
        return logmel + strength[:, None, None] * atten


def conv_bn(cin, cout, k=3, s=1, groups=1, act=True):
    layers = [nn.Conv2d(cin, cout, k, s, k // 2, groups=groups, bias=False), nn.BatchNorm2d(cout)]
    if act:
        layers.append(nn.ReLU6(inplace=True))
    return nn.Sequential(*layers)


class InvertedResidual(nn.Module):
    def __init__(self, cin, cout, stride, expand=3):
        super().__init__()
        mid = cin * expand
        self.use_res = stride == 1 and cin == cout
        self.block = nn.Sequential(conv_bn(cin, mid, 1), conv_bn(mid, mid, 3, stride, groups=mid),
                                   conv_bn(mid, cout, 1, act=False))

    def forward(self, x):
        y = self.block(x)
        return x + y if self.use_res else y


class ResBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.a = conv_bn(cin, cout, 3, stride)
        self.b = conv_bn(cout, cout, 3, 1, act=False)
        self.skip = None if stride == 1 and cin == cout else conv_bn(cin, cout, 1, stride, act=False)

    def forward(self, x):
        y = self.b(self.a(x))
        return F.relu6(y + (x if self.skip is None else self.skip(x)))


class Encoder(nn.Module):
    """Compact ResNet. Plain 3x3 convs rather than depthwise ones: they quantize
    well and are fast on both mobile CPUs and WebAssembly."""
    CFG = [(32, 2), (64, 2), (128, 2), (192, 2)]

    def __init__(self, emb_dim=EMB_DIM, width=1.0):
        super().__init__()
        c = lambda n: int(n * width)
        self.norm = nn.BatchNorm2d(1)
        self.pool = nn.AvgPool2d((1, 2))  # 10 ms -> 20 ms frames: halves compute
        layers, cin = [conv_bn(1, c(24), 3, 2)], c(24)
        for cout, s in self.CFG:
            layers.append(ResBlock(cin, c(cout), s))
            cin = c(cout)
        layers.append(conv_bn(cin, c(512), 1))
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Linear(2 * c(512), 1024), nn.ReLU(inplace=True),
                                  nn.Linear(1024, emb_dim))

    def forward(self, logmel):  # (B, M, T)
        x = self.features(self.pool(self.norm(logmel[:, None])))
        x = x.mean(2)  # pool frequency -> (B, C, T)
        x = torch.cat([x.mean(-1), x.amax(-1)], 1)
        return self.head(x)


class SoundscapeHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.BatchNorm2d(1)
        self.net = nn.Sequential(conv_bn(1, 16, 3, 2), conv_bn(16, 32, 3, 2),
                                 conv_bn(32, 48, 3, 2), conv_bn(48, 64, 3, 2))
        self.fc = nn.Linear(128, len(SOUNDSCAPE))

    def forward(self, logmel):
        x = self.net(self.norm(logmel[:, None]))
        x = x.flatten(2)
        return self.fc(torch.cat([x.mean(-1), x.amax(-1)], 1))


class Student(nn.Module):
    def __init__(self, width=0.75):
        super().__init__()
        self.frontend = Frontend()
        self.soundscape = SoundscapeHead()
        self.gate = NoiseGate()
        self.encoder = Encoder(width=width)
        # Mean teacher embedding: subtracted before cosine matching (set by training).
        self.register_buffer("emb_mean", torch.zeros(EMB_DIM))

    def forward(self, wav):
        return self.from_logmel(self.frontend(wav))

    def from_logmel(self, logmel):
        sc_logits = self.soundscape(logmel)
        anthro = torch.sigmoid(sc_logits[:, 1]).detach()
        clean = self.gate(logmel, anthro)
        return self.encoder(clean), sc_logits, logmel, clean


class Deployed(nn.Module):
    """Export wrapper: centred + L2-normalised embedding, soundscape probabilities,
    and the raw / cleaned spectrograms for display."""

    def __init__(self, student: Student):
        super().__init__()
        self.s = student

    def forward(self, wav):
        emb, sc, logmel, clean = self.s(wav)
        emb = F.normalize(emb - self.s.emb_mean, dim=-1)
        return emb, torch.sigmoid(sc), logmel, clean


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


if __name__ == "__main__":
    m = Student()
    out = m(torch.randn(2, STUDENT_SAMPLES) * 0.1)
    print([tuple(o.shape) for o in out], f"{count_params(m) / 1e6:.2f}M params", N_FRAMES, math.nan)
