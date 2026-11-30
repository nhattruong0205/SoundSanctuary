"""Export the trained student to ONNX and quantize it to int8 for the app.

  artifacts/sanctuary_fp32.onnx   reference float model
  artifacts/sanctuary_int8.onnx   static (calibrated) int8 QDQ model, used by the app
  artifacts/export_report.json    size, latency and fp32-vs-int8 fidelity

The spectrogram front end (DFT conv + mel matmul + log) and the noise gate stay
in float: they are cheap and quantizing them would hurt the quiet high-frequency
detail birds rely on. Everything else (soundscape head + encoder) is int8.
"""
import argparse
import json
import shutil
import time

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                      quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process

from config import APP_PUBLIC, ARTIFACTS, CACHE, STUDENT_SAMPLES
from model import Deployed, Student, count_params

OUTPUTS = ["embedding", "soundscape", "logmel", "clean"]


def load_student(path=ARTIFACTS / "student.pt") -> Student:
    ck = torch.load(path, map_location="cpu")
    m = Student(width=ck["width"])
    m.load_state_dict(ck["state"])
    return m.eval()


def audio_windows(win: pd.DataFrame, n: int, seed=0) -> np.ndarray:
    audio = np.memmap(CACHE / "audio32.i16", dtype=np.int16, mode="r")
    rows = win.sample(n=min(n, len(win)), random_state=seed)
    return np.stack([audio[o:o + STUDENT_SAMPLES].astype(np.float32) / 32767 for o in rows.audio_offset])


class Reader(CalibrationDataReader):
    def __init__(self, x):
        self.it = iter([{"audio": w[None]} for w in x])

    def get_next(self):
        return next(self.it, None)


def float_nodes(path) -> list[str]:
    """Front end (DFT conv, mel matmul, log) and the noise gate stay in float."""
    g = onnx.load(path).graph
    return [n.name for n in g.node if "/frontend/" in n.name or "/gate/" in n.name]


def bench(path, x, threads=1, reps=20) -> float:
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    s.run(None, {"audio": x[:1]})
    t = time.perf_counter()
    for i in range(reps):
        s.run(None, {"audio": x[i % len(x)][None]})
    return (time.perf_counter() - t) / reps * 1000


def run(path, x):
    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    outs = [s.run(None, {"audio": w[None]}) for w in x]
    return {k: np.concatenate([o[i] for o in outs]) for i, k in enumerate(OUTPUTS)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", type=int, default=200)
    args = ap.parse_args()
    student = load_student()
    dep = Deployed(student).eval()
    fp32 = ARTIFACTS / "sanctuary_fp32.onnx"
    torch.onnx.export(dep, torch.zeros(1, STUDENT_SAMPLES), fp32, input_names=["audio"], output_names=OUTPUTS,
                      dynamic_axes={"audio": {0: "batch"}, **{k: {0: "batch"} for k in OUTPUTS}},
                      opset_version=17, do_constant_folding=True)
    onnx.checker.check_model(onnx.load(fp32))

    win = pd.read_parquet(CACHE / "windows.parquet")
    train = win[(win.split == "train") & ~win.novel]
    calib = audio_windows(train, args.calib)
    test = audio_windows(win[(win.split == "test") & ~win.novel], 64, seed=1)

    pre = ARTIFACTS / "sanctuary_pre.onnx"
    quant_pre_process(str(fp32), str(pre), skip_symbolic_shape=True)
    int8 = ARTIFACTS / "sanctuary_int8.onnx"
    quantize_static(str(pre), str(int8), Reader(calib), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    calibrate_method=CalibrationMethod.Percentile, op_types_to_quantize=["Conv", "Gemm", "MatMul"],
                    nodes_to_exclude=float_nodes(str(pre)),
                    extra_options={"CalibPercentile": 99.99})
    pre.unlink(missing_ok=True)

    # Fidelity: torch vs fp32 ONNX vs int8 ONNX
    with torch.no_grad():
        ref = dep(torch.from_numpy(test))[0].numpy()
    a, b = run(fp32, test), run(int8, test)
    cos = lambda u, v: float(np.mean(np.sum(u * v, 1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1))))
    report = dict(
        params=count_params(student),
        fp32_mb=fp32.stat().st_size / 1e6,
        int8_mb=int8.stat().st_size / 1e6,
        cos_torch_vs_fp32=cos(ref, a["embedding"]),
        cos_fp32_vs_int8=cos(a["embedding"], b["embedding"]),
        soundscape_max_abs_diff=float(np.abs(a["soundscape"] - b["soundscape"]).max()),
        latency_ms_fp32_1thread=bench(fp32, test),
        latency_ms_int8_1thread=bench(int8, test),
        latency_ms_int8_4threads=bench(int8, test, threads=4),
    )
    (ARTIFACTS / "export_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    dst = APP_PUBLIC / "models"
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy(int8, dst / "sanctuary.onnx")
    print("copied int8 model ->", dst / "sanctuary.onnx")


if __name__ == "__main__":
    main()
