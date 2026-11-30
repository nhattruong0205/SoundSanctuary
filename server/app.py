"""SoundSanctuary shared-library server.

Document Mode submissions land here as *pending*. An editor reviews them on
/review (listens to the clips, looks at the photo and notes) and approves or
rejects. Approved species are served from /api/library and every device that
syncs adds them to its local library. The model is never retrained: a species
is just its embeddings plus metadata.

Run:   REVIEW_TOKEN=change-me uvicorn server.app:app --host 0.0.0.0 --port 8000
"""
import base64
import json
import os
import secrets
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field, field_validator

DB_PATH = Path(os.environ.get("SANCTUARY_DB", Path(__file__).with_name("sanctuary.db")))
REVIEW_TOKEN = os.environ.get("REVIEW_TOKEN", "")
EMB_BYTES = 1024
MAX_CLIP_BYTES = 6 * 1024 * 1024
MAX_PHOTO_BYTES = 4 * 1024 * 1024

app = FastAPI(title="SoundSanctuary review server")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@contextmanager
def conn():
    c = sqlite3.connect(DB_PATH)
    c.row_factory = sqlite3.Row
    try:
        yield c
        c.commit()
    finally:
        c.close()


def init_db():
    with conn() as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS submissions (
            id TEXT PRIMARY KEY, client_id TEXT, common TEXT NOT NULL, sci TEXT, notes TEXT,
            status TEXT NOT NULL DEFAULT 'pending', review_note TEXT,
            created_at TEXT NOT NULL, reviewed_at TEXT,
            exemplars TEXT NOT NULL, photo_type TEXT, photo BLOB);
        CREATE TABLE IF NOT EXISTS clips (
            id TEXT PRIMARY KEY, submission_id TEXT NOT NULL REFERENCES submissions(id), wav BLOB NOT NULL);
        """)


init_db()


def now():
    return datetime.now(timezone.utc).isoformat()


class Exemplar(BaseModel):
    e: str  # base64 int8 embedding (1024 bytes)
    lat: float | None = Field(None, ge=-90, le=90)
    lon: float | None = Field(None, ge=-180, le=180)
    date: str
    clip: str | None = None
    start: float = 0

    @field_validator("e")
    @classmethod
    def check_emb(cls, v):
        try:
            raw = base64.b64decode(v, validate=True)
        except Exception as ex:
            raise ValueError("embedding is not base64") from ex
        if len(raw) != EMB_BYTES:
            raise ValueError(f"embedding must be {EMB_BYTES} bytes")
        return v


class Clip(BaseModel):
    id: str = Field(max_length=64)
    wav: str


class Photo(BaseModel):
    type: str = Field(pattern=r"^image/(jpeg|png|webp)$")
    data: str


class Submission(BaseModel):
    client_id: str = Field(max_length=64)
    common: str = Field(min_length=1, max_length=120)
    sci: str = Field("", max_length=160)
    notes: str = Field("", max_length=4000)
    exemplars: list[Exemplar] = Field(min_length=1, max_length=120)
    clips: list[Clip] = Field(default_factory=list, max_length=12)
    photo: Photo | None = None


class Review(BaseModel):
    action: str = Field(pattern="^(approve|reject)$")
    note: str = Field("", max_length=1000)


def require_reviewer(x_review_token: str | None = Header(None), token: str | None = Query(None)):
    given = x_review_token or token or ""
    if not REVIEW_TOKEN or not secrets.compare_digest(given, REVIEW_TOKEN):
        raise HTTPException(401, "reviewer token required (set REVIEW_TOKEN on the server)")


def public(row, with_exemplars=True):
    ex = json.loads(row["exemplars"]) if with_exemplars else []
    return dict(id=row["id"], common=row["common"], sci=row["sci"] or "", notes=row["notes"] or "",
                status=row["status"], review_note=row["review_note"] or "",
                exemplars=[{k: e.get(k) for k in ("e", "lat", "lon", "date")} for e in ex])


@app.post("/api/submissions")
def create_submission(s: Submission):
    sid = uuid.uuid4().hex[:12]
    photo = None
    if s.photo:
        photo = base64.b64decode(s.photo.data)
        if len(photo) > MAX_PHOTO_BYTES:
            raise HTTPException(413, "photo too large")
    clips = []
    for c in s.clips:
        wav = base64.b64decode(c.wav)
        if len(wav) > MAX_CLIP_BYTES or wav[:4] != b"RIFF":
            raise HTTPException(413, "each clip must be a WAV under 6 MB")
        clips.append((f"{sid}-{c.id}"[:80], sid, wav))
    with conn() as c:
        c.execute("INSERT INTO submissions (id, client_id, common, sci, notes, created_at, exemplars, photo_type, photo)"
                  " VALUES (?,?,?,?,?,?,?,?,?)",
                  (sid, s.client_id, s.common.strip(), s.sci.strip(), s.notes.strip(), now(),
                   json.dumps([e.model_dump() for e in s.exemplars]), s.photo.type if s.photo else None, photo))
        c.executemany("INSERT INTO clips (id, submission_id, wav) VALUES (?,?,?)", clips)
    return {"id": sid, "status": "pending"}


@app.get("/api/submissions/status")
def submission_status(ids: str = Query(..., max_length=2000)):
    wanted = [i for i in ids.split(",") if i][:200]
    with conn() as c:
        rows = c.execute(f"SELECT * FROM submissions WHERE id IN ({','.join('?' * len(wanted))})", wanted).fetchall()
    return [public(r, with_exemplars=False) for r in rows]


@app.get("/api/library")
def library():
    with conn() as c:
        rows = c.execute("SELECT * FROM submissions WHERE status='approved' ORDER BY reviewed_at").fetchall()
    return [public(r) for r in rows]


@app.get("/api/review/submissions", dependencies=[Depends(require_reviewer)])
def review_list(status: str = Query("pending", pattern="^(pending|approved|rejected)$")):
    with conn() as c:
        rows = c.execute("SELECT * FROM submissions WHERE status=? ORDER BY created_at", (status,)).fetchall()
        out = []
        for r in rows:
            clips = [x["id"] for x in c.execute("SELECT id FROM clips WHERE submission_id=?", (r["id"],))]
            ex = json.loads(r["exemplars"])
            out.append(dict(public(r, with_exemplars=False), created_at=r["created_at"], clips=clips,
                            has_photo=r["photo"] is not None, n_exemplars=len(ex),
                            locations=sorted({(e["lat"], e["lon"], e["date"]) for e in ex}, key=str)))
    return out


@app.get("/api/review/clips/{clip_id}", dependencies=[Depends(require_reviewer)])
def review_clip(clip_id: str):
    with conn() as c:
        row = c.execute("SELECT wav FROM clips WHERE id=?", (clip_id,)).fetchone()
    if not row:
        raise HTTPException(404)
    return Response(row["wav"], media_type="audio/wav")


@app.get("/api/review/photo/{sid}", dependencies=[Depends(require_reviewer)])
def review_photo(sid: str):
    with conn() as c:
        row = c.execute("SELECT photo, photo_type FROM submissions WHERE id=?", (sid,)).fetchone()
    if not row or row["photo"] is None:
        raise HTTPException(404)
    return Response(row["photo"], media_type=row["photo_type"])


@app.post("/api/review/submissions/{sid}", dependencies=[Depends(require_reviewer)])
def review(sid: str, r: Review):
    status = "approved" if r.action == "approve" else "rejected"
    with conn() as c:
        cur = c.execute("UPDATE submissions SET status=?, review_note=?, reviewed_at=? WHERE id=?",
                        (status, r.note.strip(), now(), sid))
    if cur.rowcount == 0:
        raise HTTPException(404)
    return {"id": sid, "status": status}


@app.get("/review")
def review_page():
    return FileResponse(Path(__file__).with_name("review.html"))
