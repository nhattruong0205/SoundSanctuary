"""Download the training/evaluation audio.

* Bird recordings: BirdSet metadata (Hugging Face) is used as an index of
  Xeno-canto recordings; individual files are downloaded from xeno-canto.org.
  (The Xeno-canto search API needs a key, single-file downloads do not.)
* Noise / non-bird audio: ESC-50 (CC BY-NC 3.0).
* Species names: eBird taxonomy.

Usage:
    python ml/fetch_data.py --subset HSN --per-species 30
"""
import argparse
import io
import json
import random
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests
from tqdm import tqdm

from config import DATA, RAW

BIRDSET = "https://huggingface.co/datasets/DBD-research-group/BirdSet/resolve/data"
ESC50_ZIP = "https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip"
EBIRD_TAX = "https://api.ebird.org/v2/ref/taxonomy/ebird?fmt=csv&species={codes}"
UA = {"User-Agent": "SoundSanctuary-research/0.1"}
EXT = {"audio/mpeg": "mp3", "audio/wav": "wav", "audio/x-wav": "wav",
       "audio/ogg": "ogg", "audio/flac": "flac", "audio/x-flac": "flac"}


def fetch_metadata(subset: str) -> pd.DataFrame:
    path = DATA / "meta" / f"{subset}_metadata_train.parquet"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(f"{BIRDSET}/{subset}/{subset}_metadata_train.parquet", headers=UA, timeout=120)
        r.raise_for_status()
        path.write_bytes(r.content)
    meta = pd.read_parquet(path)
    return meta.reset_index() if "id" not in meta.columns else meta


def select(meta: pd.DataFrame, per_species: int, seed: int, min_recs: int) -> pd.DataFrame:
    m = meta[(meta.source == "xenocanto") & meta.quality.isin(["A", "B"])
             & meta.length.between(4, 180)].drop_duplicates("id").copy()
    rng = random.Random(seed)
    have = {p.stem for p in (RAW / "xc").glob("*/XC*.*")}
    rows = []
    for code, g in m.groupby("ebird_code"):
        if len(g) < min_recs:
            continue
        idx = list(g.index)
        rng.shuffle(idx)
        # Prefer files already on disk, then quality A, so re-runs and extensions are cheap.
        idx.sort(key=lambda i: (f"XC{m.at[i, 'id']}" not in have, m.at[i, "quality"] != "A"))
        rows.append(m.loc[idx[:per_species]])
    return pd.concat(rows)


def download_xc(row) -> str | None:
    dest_dir = RAW / "xc" / row.ebird_code
    dest_dir.mkdir(parents=True, exist_ok=True)
    existing = list(dest_dir.glob(f"XC{row.id}.*"))
    if existing:
        return str(existing[0].relative_to(DATA))
    for attempt in range(3):
        try:
            r = requests.get(f"https://xeno-canto.org/{row.id}/download", headers=UA, timeout=120)
            if r.status_code == 200 and r.headers.get("content-type", "").startswith("audio"):
                ext = EXT.get(r.headers["content-type"].split(";")[0], "mp3")
                out = dest_dir / f"XC{row.id}.{ext}"
                out.write_bytes(r.content)
                return str(out.relative_to(DATA))
        except requests.RequestException:
            pass
        time.sleep(2 * (attempt + 1))
    return None


def fetch_taxonomy(codes):
    r = requests.get(EBIRD_TAX.format(codes=",".join(sorted(codes))), headers=UA, timeout=60)
    r.raise_for_status()
    tax = pd.read_csv(io.StringIO(r.text))
    return tax.rename(columns={"SPECIES_CODE": "ebird_code", "SCIENTIFIC_NAME": "sci_name",
                               "COMMON_NAME": "common_name", "FAMILY_COM_NAME": "family"})[
        ["ebird_code", "sci_name", "common_name", "family"]]


def fetch_esc50():
    dest = RAW / "esc50"
    if (dest / "meta" / "esc50.csv").exists():
        return
    print("Downloading ESC-50 (~600 MB)…")
    r = requests.get(ESC50_ZIP, headers=UA, timeout=1800)
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        for name in z.namelist():
            rel = name.split("/", 1)[1] if "/" in name else ""
            if rel.startswith(("audio/", "meta/")) and not name.endswith("/"):
                out = dest / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(z.read(name))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="HSN,SSW,POW",
                    help="comma-separated BirdSet subsets (HSN=Sierra Nevada, SSW=New York, POW=Pennsylvania, …)")
    ap.add_argument("--per-species", type=int, default=16)
    ap.add_argument("--min-recs", type=int, default=8, help="skip species with fewer good recordings")
    ap.add_argument("--workers", type=int, default=4, help="keep this small: be polite to xeno-canto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-esc50", action="store_true")
    args = ap.parse_args()

    meta = pd.concat([fetch_metadata(s.strip()) for s in args.subset.split(",")], ignore_index=True)
    sel = select(meta, args.per_species, args.seed, args.min_recs)
    print(f"{len(sel)} recordings across {sel.ebird_code.nunique()} species")

    paths = {}
    with ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(download_xc, row): row.id for row in sel.itertuples()}
        for f in tqdm(as_completed(futs), total=len(futs), desc="xeno-canto"):
            paths[futs[f]] = f.result()
    sel["path"] = sel.id.map(paths)
    missing = sel.path.isna().sum()
    if missing:
        print(f"warning: {missing} downloads failed and are skipped")
    sel = sel.dropna(subset=["path"])

    out = sel[["id", "ebird_code", "path", "lat", "long", "quality", "length",
               "license", "recordist", "local_time"]].rename(columns={"long": "lon"})
    out["detected_events"] = sel.detected_events.map(
        lambda ev: json.dumps([[float(a), float(b)] for a, b in ev]) if ev is not None else "[]")
    out.to_csv(DATA / "recordings.csv", index=False)

    fetch_taxonomy(out.ebird_code.unique()).to_csv(DATA / "species.csv", index=False)
    if not args.skip_esc50:
        fetch_esc50()
    print("done ->", DATA / "recordings.csv")


if __name__ == "__main__":
    main()
