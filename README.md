# SoundSanctuary

An on-device bird-sound identifier that separates nature from noise, names the
birds, and learns new species from a few recordings without retraining.
CS6301 project (Nhat Truong, Josh Nigam).

```
microphone / file ──► 3 s windows @ 32 kHz ──► one ONNX model (int8, 4.4 MB) ──► cosine match ──► species · score · time
                                              │                                     ▲              or "unknown bird"
                                              ├─ log-mel front end                  │
                                              ├─ soundscape head: bird / engines-   reference library
                                              │  aircraft / wind-water / insects    (built-in + documented
                                              ├─ noise gate (strength = P(engine))   + shared) × GPS/season prior
                                              └─ encoder → 1024-d embedding
                                                 (distilled from BirdNET 2.4)
```

| Folder | What it is |
|---|---|
| [ml/](ml/) | Python pipeline: data → BirdNET teacher → distillation → int8 ONNX → library → evaluation |
| [app/](app/) | The app: installable, offline web app (React + onnxruntime-web). Runs on phones and desktops |
| [server/](server/) | Optional review server for Document Mode (FastAPI + SQLite) |

## How the design maps to the proposal

| Proposal | Implementation |
|---|---|
| Distil a small student from BirdNET | [ml/train_student.py](ml/train_student.py): cosine loss to BirdNET 2.4's 1024-d embeddings. The student never sees species labels |
| Low-bit quantization, < 10 MB | [ml/export.py](ml/export.py): static per-channel int8 (QDQ). The spectrogram front end and gate stay in float |
| < 100 ms per window, offline | onnxruntime-web WASM in a Web Worker. All assets precached by a service worker |
| Suppress engines/aircraft, keep wind/water/insects | Soundscape head predicts `anthro`. A spectral gate is applied only in proportion to P(anthro). Distillation pairs noisy input with the *clean* teacher target |
| Report the soundscape | Four bars per window: birdsong, engines/aircraft, wind/water/rain, insects/frogs/mammals |
| Embedding matching, open set | Max cosine to exemplars. A threshold calibrated on validation data turns low scores into "unknown" |
| GPS + time-of-year grounding | Built-in species: BirdNET's range model precomputed on a 5° × 12-month grid. User species: kernel around where/when they were documented |
| Identify Mode | Live listening (analyses every 1.5 s) or file upload: species, similarity, timestamp, spectrogram (raw/cleaned) |
| Document Mode | Record/upload calls → model picks the call windows → embeddings saved with name, GPS, date, photo, notes. Usable immediately on the device |
| Editorial review, shared library | `server/`: submissions queue, `/review` page for editors, approved species sync to every device |

## Run it

### 1. Python environment (once)

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

### 2. Build the model (data → trained, quantized model + library)

```bash
ml/run_pipeline.sh
```

This downloads ~3.6 GB (105 North American species, ≤16 recordings each, from
Xeno-canto via the BirdSet HSN + SSW + POW index (Sierra Nevada, New York,
Pennsylvania), plus ESC-50), runs BirdNET over every window, trains the student on the
CPU, and writes `app/public/models/` and `app/public/demo/`. Metrics land in
[ml/artifacts/eval.md](ml/artifacts/eval.md). Each step can also be run on its own.

Ten species are held out entirely (no distillation, not in the built-in
library). They are the "new species" used to test Document Mode. The
American Robin is one of them and is the "Mystery bird" demo. After the
species that BirdNET does not cover or that have no usable calls are dropped,
the built-in library has 93 species. On this laptop (i9, CPU only) the whole
run took about 2 h: 1 h 13 min for the teacher pass and 48 min for training.

Results from that run (full tables in `ml/artifacts/eval.md`):

| Metric | BirdNET teacher | Student (int8, in app) |
|---|---|---|
| Top-1, seen species, held-out recordings | 93.3% | 51.5% |
| Top-1, novel species after 5-recording enrolment | 87.4% | 13.1% |
| Non-bird audio rejected | 95.7% | 90.3% |
| Top-1 at 0 dB engine noise (300 windows) | 92.0% | 42.3% |
| Size / latency per 3 s window | ~52 MB | 4.4 MB / 2–10 ms |

### 3. Run the app

```bash
cd app
npm install
npm run dev          # http://localhost:5173 (desktop; mic works on localhost)
npm run dev:phone    # https://<your-LAN-IP>:5173 for a phone on the same Wi-Fi
                     # (self-signed certificate: accept the warning; phones need HTTPS for the mic)
npm run build        # production build in app/dist (any static HTTPS host works)
```

Open it once while online. After that it works offline, and "Add to Home
Screen" installs it like an app.

Demo flow:
1. **Identify → Try a sample → "Mystery bird"**: American Robin is not in the built-in library. With the current student it is mislabelled (Baltimore Oriole, Scarlet Tanager…) instead of coming back *Unknown bird*, which is the open-set weakness listed under limitations.
2. Tap **Document this call**, or go to **Document → Load sample clips**. The three enrolment recordings fill in. Save.
3. Back in **Identify → Re-analyse**: the same held-out recording now comes back as American Robin in 2 of its 5 windows, at 88–89%.
4. **"Northern Cardinal + airplane noise"**: the soundscape shows engine noise. Toggle *Show cleaned audio* to see the gate.

### 4. Optional: review server

```bash
REVIEW_TOKEN=pick-a-secret .venv/bin/uvicorn server.app:app --host 0.0.0.0 --port 8000
```

In the app: **Settings → Shared library → `http://<server>:8000` → Save**. Then
"Save & submit for review" appears in Document Mode. Editors open
`http://<server>:8000/review` with the token, listen to clips, and approve or
reject. **Sync now** on any device pulls approved species.

### Tests

```bash
.venv/bin/python -m pytest server -q   # review workflow
cd app && npm test                     # matching, priors, open-set decision, event merging
```

## Native apps

The proposal named TensorFlow Lite / Core ML. This machine has no Xcode or
Android SDK, so the app ships as an installable web app running the same
quantized model through onnxruntime (WASM). To produce store apps from the same
code, wrap it with Capacitor once the toolchains are installed:

```bash
cd app && npm i @capacitor/core @capacitor/cli @capacitor/ios @capacitor/android
npx cap init SoundSanctuary edu.cs6301.soundsanctuary --web-dir dist
npm run build && npx cap add ios && npx cap add android && npx cap open ios
```

## Data and licences

- Bird audio: Xeno-canto recordings (CC BY-NC-SA / BY-NC-ND etc.). Each reference embedding and demo clip keeps its XC id, recordist and licence, shown in the app's Library.
- ESC-50 (CC BY-NC 3.0) for noise and non-bird sounds.
- BirdNET 2.4 (CC BY-NC-SA 4.0) as teacher and range model.

All of it is non-commercial, which is fine for coursework but not for a commercial release.

## Known limitations

- The student is well below BirdNET's accuracy because the training data is small (about 10 training recordings per species, at most 30 s each). Validation accuracy levelled off by epoch 25, so the limit is data, not training time. It is weakest at few-shot enrolment of new species and at rejecting species it does not know. In the demo, the Mystery bird is labelled as other species before enrolment and as American Robin after. More distillation audio (it needs no labels, so unlabelled field recordings work) and a GPU are the main levers.
- int8 quantization lowers seen-species top-1 by about 4 points against fp32 (embedding cosine 0.95). Keeping the last layers in float would recover part of that.
- Noise mixing during training happens in the log-mel domain (power addition, phase ignored), which approximates real mixtures.
- The soundscape head learned "bird" from focal Xeno-canto recordings and ESC-50, so treat its bird score as a hint.
- The shared library has no user accounts. Anyone with the URL can submit, and only reviewers with the token can approve.
