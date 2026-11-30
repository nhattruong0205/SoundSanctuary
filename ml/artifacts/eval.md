# SoundSanctuary evaluation

Seen species: 93 · novel (held-out) species: amerob, comyel, easkin, herthr, houfin, kenwar, norfli, ovenbi1, woothr, yelwar

## Closed set (held-out recordings, seen species)

| Embedder | Top-1 | Top-3 |
|---|---|---|
| teacher | 93.3% | 98.6% |
| student | 51.5% | 65.5% |

## Few-shot enrolment of novel species (no retraining)

| Embedder | k=1 | k=3 | k=5 | seen top-1 after k=5 |
|---|---|---|---|---|
| teacher | 64.1% ± 5.2 | 83.2% ± 1.1 | 87.4% ± 0.9 | 93.1% |
| student | 4.4% ± 2.0 | 9.4% ± 2.9 | 13.1% ± 0.8 | 50.7% |

## Open set (threshold calibrated on validation split)

| Embedder | τ | AUROC vs non-bird | AUROC vs un-enrolled species | known accepted | non-bird rejected | un-enrolled rejected |
|---|---|---|---|---|---|---|
| teacher | 0.388 | 0.954 | 0.943 | 82.7% | 95.7% | 94.3% |
| student | 0.747 | 0.928 | 0.649 | 80.7% | 90.3% | 30.2% |

## Mechanical noise (top-1, 300 test windows)

| Condition | BirdNET teacher | Student int8 | Student fp32, gate on | Student fp32, gate off |
|---|---|---|---|---|
| clean | 95.3% | 54.7% | 58.7% | 59.0% |
| snr_10dB | 92.7% | 51.0% | 59.7% | 58.7% |
| snr_0dB | 92.0% | 42.3% | 55.0% | 52.7% |

## Soundscape head (AUROC)

bird: 0.933 · anthro: 0.526 · geo: 0.723 · bio: 0.663

## Size and latency (desktop CPU, onnxruntime)

- Parameters: 3.13 M
- Model file: 13.66 MB fp32 → **4.38 MB int8** (BirdNET teacher: ~51.7 MB)
- Latency per 3 s window: 5.7 ms fp32 · 5.3 ms int8 (1 thread) · 2.3 ms int8 (4 threads)
- int8 vs fp32 embedding cosine: 0.9480
