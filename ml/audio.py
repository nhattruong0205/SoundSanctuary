from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def load_audio(path, sr: int, max_s: float | None = None, start_s: float = 0.0) -> np.ndarray:
    """Decode any libsndfile-supported file (wav/flac/ogg/mp3) to mono float32 at `sr`."""
    with sf.SoundFile(str(path)) as f:
        if start_s > 0:
            f.seek(min(int(start_s * f.samplerate), max(0, f.frames - 1)))
        frames = -1 if max_s is None else int(max_s * f.samplerate)
        x = f.read(frames=frames, dtype="float32", always_2d=True)
        src = f.samplerate
    x = x.mean(axis=1)
    return resample(x, src, sr)


def resample(x: np.ndarray, src: int, dst: int) -> np.ndarray:
    if src == dst:
        return x.astype(np.float32)
    g = gcd(src, dst)
    return resample_poly(x, dst // g, src // g).astype(np.float32)


def frame(x: np.ndarray, sr: int, seg_s: float, hop_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Slice into fixed windows (last one zero-padded). Returns (windows, start_seconds)."""
    n, h = int(seg_s * sr), int(hop_s * sr)
    if len(x) < n:
        x = np.pad(x, (0, n - len(x)))
    starts = list(range(0, len(x) - n + 1, h))
    if (len(x) - n) % h and len(x) - starts[-1] > n // 2:
        starts.append(len(x) - n)
    return np.stack([x[s:s + n] for s in starts]), np.array(starts) / sr


def mix_at_snr(signal: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    ps = np.mean(signal ** 2) + 1e-10
    pn = np.mean(noise ** 2) + 1e-10
    return signal + noise * np.sqrt(ps / (pn * 10 ** (snr_db / 10)))
