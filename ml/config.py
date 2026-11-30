"""Shared constants for the SoundSanctuary ML pipeline.

The student front-end constants are mirrored in app/src/lib/constants.ts —
change both together.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Overridable so a small dry run can use its own folders.
DATA = Path(os.environ.get("SANCTUARY_DATA", ROOT / "data"))
RAW = DATA / "raw"
CACHE = DATA / "cache"
ARTIFACTS = Path(os.environ.get("SANCTUARY_ARTIFACTS", ROOT / "ml" / "artifacts"))
APP_PUBLIC = Path(os.environ.get("SANCTUARY_APP_PUBLIC", ROOT / "app" / "public"))

# Teacher: BirdNET 2.4 (3 s @ 48 kHz -> 1024-d embedding)
TEACHER_SR = 48_000
SEG_S = 3.0
TEACHER_SAMPLES = int(TEACHER_SR * SEG_S)
EMB_DIM = 1024
BIRDNET_DIR = Path.home() / "Library/Application Support/birdnet"
TEACHER_EMB_TENSOR = "model/GLOBAL_AVG_POOL/Mean"

# Student: 3 s @ 32 kHz, log-mel computed inside the model
STUDENT_SR = 32_000
STUDENT_SAMPLES = int(STUDENT_SR * SEG_S)
N_FFT = 512
HOP = 320
N_MELS = 64
FMIN = 150.0
FMAX = 15_000.0

# Window hop used when slicing recordings into 3 s segments
TRAIN_HOP_S = 1.5
INFER_HOP_S = 1.5

# ESC-50 categories treated as anthropogenic (mechanical) noise.
ANTHRO_CLASSES = [
    "airplane", "engine", "train", "helicopter", "chainsaw",
    "car_horn", "siren", "hand_saw", "church_bells", "vacuum_cleaner",
]
# ESC-50 natural, non-bird sounds (geophony + non-avian biophony). They are
# kept by the clean-up step and used as "should be unknown" open-set probes.
# Bird classes (chirping_birds, crow, hen, rooster) are deliberately absent.
NATURAL_CLASSES = [
    "rain", "sea_waves", "crackling_fire", "crickets", "insects", "wind",
    "water_drops", "pouring_water", "thunderstorm", "frog", "dog", "cow",
    "pig", "sheep", "cat",
]
