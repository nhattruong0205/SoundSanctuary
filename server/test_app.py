"""Smoke tests for the review workflow:  ../.venv/bin/python -m pytest server -q"""
import base64
import importlib
import os

from fastapi.testclient import TestClient


def make_client(tmp_path):
    os.environ["SANCTUARY_DB"] = str(tmp_path / "t.db")
    os.environ["REVIEW_TOKEN"] = "secret"
    import server.app as mod
    importlib.reload(mod)
    return TestClient(mod.app)


def wav():
    import io, struct, wave
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(32000)
        w.writeframes(struct.pack("<100h", *([0] * 100)))
    return base64.b64encode(b.getvalue()).decode()


def test_submit_review_sync(tmp_path):
    c = make_client(tmp_path)
    emb = base64.b64encode(bytes(range(256)) * 4).decode()
    body = dict(client_id="dev1", common="Rock Wren", sci="Salpinctes obsoletus", notes="talus slope",
                exemplars=[dict(e=emb, lat=37.7, lon=-119.5, date="2026-06-01", clip="c1")],
                clips=[dict(id="c1", wav=wav())])
    sid = c.post("/api/submissions", json=body).json()["id"]
    assert c.get("/api/library").json() == []
    assert c.get("/api/review/submissions").status_code == 401
    h = {"X-Review-Token": "secret"}
    pending = c.get("/api/review/submissions", headers=h).json()
    assert pending[0]["id"] == sid and pending[0]["clips"]
    assert c.get(f"/api/review/clips/{pending[0]['clips'][0]}?token=secret").content[:4] == b"RIFF"
    assert c.post(f"/api/review/submissions/{sid}", json=dict(action="approve", note="ok"), headers=h).status_code == 200
    lib = c.get("/api/library").json()
    assert lib[0]["common"] == "Rock Wren" and lib[0]["exemplars"][0]["e"] == emb
    st = c.get(f"/api/submissions/status?ids={sid}").json()
    assert st[0]["status"] == "approved"


def test_rejects_bad_embedding(tmp_path):
    c = make_client(tmp_path)
    bad = dict(client_id="d", common="X", exemplars=[dict(e="AAAA", date="2026-01-01")])
    assert c.post("/api/submissions", json=bad).status_code == 422
