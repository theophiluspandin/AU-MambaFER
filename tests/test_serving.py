import cv2
import numpy as np
import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402
from starlette.websockets import WebSocketDisconnect  # noqa: E402

from serving import app as server  # noqa: E402


class FakePredictor:
    classes = ["Happy", "Sad"]
    num_frames = 4
    ready = True

    def __init__(self):
        self.calls = []

    def predict(self, frames):
        self.calls.append(frames.shape)
        return {"label": "Happy", "probs": {"Happy": 0.9, "Sad": 0.1}, "face_found": False}

    def explain(self, frames):
        self.calls.append(("explain", frames.shape))
        return {"label": "Happy", "top_aus": [], "note": "n"}


@pytest.fixture
def client(monkeypatch):
    fake = FakePredictor()
    server.app.state.predictor = fake  # starlette State does not support monkeypatch undo
    monkeypatch.setattr(server, "MAX_FPS", 1e9)  # no frame dropped in tests
    monkeypatch.setattr(server, "STRIDE", 2)
    yield TestClient(server.app), fake
    server.app.state.predictor = None
    server.app.state.hub = None
    server.app.state.connections = 0


def _jpeg() -> bytes:
    return cv2.imencode(".jpg", np.zeros((32, 32, 3), np.uint8))[1].tobytes()


def test_health_and_index(client):
    c, _ = client
    h = c.get("/health").json()
    assert h["status"] == "ok" and h["model_loaded"] and h["num_frames"] == 4
    page = c.get("/").text
    assert "not stored" in page and "decisions about people" in page


def test_websocket_buffers_then_predicts(client):
    c, fake = client
    with c.websocket_connect("/ws") as ws:
        msgs = []
        for _ in range(4):
            ws.send_bytes(_jpeg())
            if len(msgs) < 3:
                msgs.append(ws.receive_json())
        msgs.append(ws.receive_json())
    assert [m.get("buffering") for m in msgs[:3]] == [1, 2, 3]
    assert msgs[3]["label"] == "Happy" and "latency_ms" in msgs[3]
    assert fake.calls == [(4, 32, 32, 3)]


def test_connection_cap(client, monkeypatch):
    c, _ = client
    monkeypatch.setattr(server, "MAX_CONNECTIONS", 0)
    with pytest.raises(WebSocketDisconnect), c.websocket_connect("/ws") as ws:
        ws.receive_json()


def test_upload_rejects_non_video(client):
    c, _ = client
    r = c.post("/predict-video", files={"file": ("x.mp4", b"not a video", "video/mp4")})
    assert r.status_code == 422


def test_rate_limit_drops_fast_frames(client, monkeypatch):
    c, _ = client
    monkeypatch.setattr(server, "MAX_FPS", 0.001)  # one frame per 1000 s
    with c.websocket_connect("/ws") as ws:
        ws.send_bytes(_jpeg())
        assert ws.receive_json()["buffering"] == 1
        ws.send_bytes(_jpeg())  # dropped by the rate limit: no reply, connection stays open
        assert server.app.state.connections == 1


def test_decompression_bomb_frame_rejected():
    big = cv2.imencode(".jpg", np.zeros((1200, 2000, 3), np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 10])
    assert len(big[1]) < server.MAX_FRAME_BYTES  # small on the wire
    assert server.decode_jpeg(big[1].tobytes()) is None  # but over MAX_PIXELS when decoded
    assert server.decode_jpeg(b"not an image") is None
    assert server.decode_jpeg(_jpeg()).shape == (32, 32, 3)


def _video(tmp_path, w, h, n=20):
    path = str(tmp_path / "v.avi")
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10, (w, h))
    for i in range(n):
        out.write(np.full((h, w, 3), i * 10, np.uint8))
    out.release()
    return path


def test_read_video_keeps_only_sampled_frames(tmp_path):
    frames = server.read_video(_video(tmp_path, 64, 48), 4)
    assert frames.shape == (4, 48, 64, 3)
    assert server.read_video(_video(tmp_path, 2000, 1200, n=2), 4) is None  # over MAX_PIXELS


def test_upload_body_limits(client, tmp_path):
    c, fake = client
    r = c.post(
        "/predict-video",
        content=b"x",
        headers={"content-length": str(server.MAX_UPLOAD_BYTES + 200_000)},
    )
    assert r.status_code == 413
    with open(_video(tmp_path, 64, 48), "rb") as f:
        r = c.post("/predict-video", files={"file": ("v.avi", f, "video/x-msvideo")})
    assert r.status_code == 200 and r.json()["label"] == "Happy"
    assert fake.calls == [(4, 48, 64, 3)]


def test_websocket_explain_and_rate_limit(client, monkeypatch):
    c, fake = client
    with c.websocket_connect("/ws") as ws:
        ws.send_text("explain")
        assert "explain_error" in ws.receive_json()  # buffer not full yet
        for _ in range(4):
            ws.send_bytes(_jpeg())
        msgs = [ws.receive_json() for _ in range(4)]  # 3 buffering + 1 prediction
        assert msgs[-1]["label"] == "Happy"
        ws.send_text("explain")
        assert ws.receive_json()["explain"]["label"] == "Happy"
        ws.send_text("explain")
        assert "explain_error" in ws.receive_json()  # rate limit: one per 5 s
    assert ("explain", (4, 32, 32, 3)) in fake.calls


def test_upload_with_explain(client, tmp_path):
    c, fake = client
    with open(_video(tmp_path, 64, 48), "rb") as f:
        r = c.post("/predict-video?explain=true", files={"file": ("v.avi", f, "video/x-msvideo")})
    assert r.status_code == 200 and r.json()["explain"]["label"] == "Happy"


def test_explain_clip_tiny_model_without_landmarker(make_cfg, monkeypatch):
    import serving.explain as ex
    from aumambafer.models import build_model

    monkeypatch.setattr(ex, "LANDMARKER", "/nonexistent.task")
    monkeypatch.setattr(ex, "_DETECTOR", None)
    cfg = make_cfg(dataset="dfew")
    model = build_model(cfg).eval()
    s = cfg["model"]["backbone"]["timm_kwargs"]["img_size"]
    out = ex.explain_clip(
        model,
        torch_randn(1, 4, 3, s, s),
        np.zeros((4, s, s, 3), np.uint8),
        cfg["data"]["classes"],
        "cpu",
    )
    assert out["image"].startswith("data:image/png;base64,") and len(out["timeline"]) == 4
    assert out["face_found"] is False and out["top_regions"] == []
    assert out["image_full"].startswith("data:image/png;base64,")


def torch_randn(*shape):
    import torch

    return torch.randn(*shape)


def test_upload_timeline_segments(client, tmp_path):
    c, fake = client
    with open(_video(tmp_path, 64, 48, n=60), "rb") as f:  # 60 frames at 10 fps = 6 s
        r = c.post("/predict-video?timeline=true", files={"file": ("v.avi", f, "video/x-msvideo")})
    out = r.json()
    assert r.status_code == 200 and len(out["timeline"]) == 3  # three 2-second segments
    assert [s["start"] for s in out["timeline"]] == [0.0, 2.0, 4.0]
    assert out["overall"]["label"] == "Happy" and set(out["overall"]["probs"]) == {"Happy", "Sad"}


def test_page_and_static_files_are_revalidated(client):
    c, _ = client
    for path in ("/", "/static/app.js", "/static/style.css"):
        assert c.get(path).headers["cache-control"] == "no-cache", path


def test_pwa_files(client):
    c, _ = client
    sw = c.get("/sw.js")
    assert sw.status_code == 200 and "javascript" in sw.headers["content-type"]
    assert "never cached" in sw.text and sw.headers["cache-control"] == "no-cache"
    m = c.get("/manifest.webmanifest")
    assert m.status_code == 200 and m.headers["content-type"].startswith(
        "application/manifest+json"
    )
    assert m.json()["display"] == "standalone" and len(m.json()["icons"]) == 2
    assert 'rel="manifest"' in c.get("/").text


def test_models_lists_v1_options_whose_checkpoint_exists(client, tmp_path, monkeypatch):
    c, _ = client
    assert [m["id"] for m in c.get("/models").json()["models"]] == ["main"]
    (tmp_path / "dfew.pth").write_bytes(b"")
    (tmp_path / "ravdess.pth").write_bytes(b"")
    monkeypatch.setenv("DEMO_V1_DIR", str(tmp_path))
    server.app.state.hub = None
    models = c.get("/models").json()["models"]
    assert [m["id"] for m in models] == ["main", "v1-dfew", "v1-ravdess"]
    assert models[0]["explain"] and not models[1]["explain"]
    assert models[2]["classes"][1] == "calm"


def test_unknown_model_is_refused(client, tmp_path):
    c, _ = client
    with pytest.raises(WebSocketDisconnect) as e, c.websocket_connect("/ws?model=nope") as ws:
        ws.receive_json()
    assert e.value.code == 1008
    assert server.app.state.connections == 0
    with open(_video(tmp_path, 64, 48), "rb") as f:
        r = c.post("/predict-video?model=nope", files={"file": ("v.avi", f, "video/x-msvideo")})
    assert r.status_code == 404


def test_v1_model_predicts_but_does_not_explain(client, monkeypatch):
    c, _ = client

    class V1Fake(FakePredictor):
        can_explain = False

    v1 = V1Fake()
    hub = server.hub()
    monkeypatch.setattr(hub, "v1", {"v1-dfew": {}})
    monkeypatch.setattr(hub, "get", lambda model_id: v1 if model_id == "v1-dfew" else hub.main)
    with c.websocket_connect("/ws?model=v1-dfew") as ws:
        assert ws.receive_json() == {"loading": "v1-dfew"}
        for _ in range(4):
            ws.send_bytes(_jpeg())
        msgs = [ws.receive_json() for _ in range(4)]
        assert msgs[-1]["label"] == "Happy"
        ws.send_text("explain")
        assert ws.receive_json() == {"explain_error": server.NO_EXPLAIN}
    assert v1.calls and not any(c[0] == "explain" for c in v1.calls if isinstance(c, tuple))


def test_model_is_loaded_once_under_parallel_health_checks(monkeypatch):
    import threading
    import time

    from serving import inference

    loads = []

    def slow_load():
        loads.append(1)
        time.sleep(0.2)
        return FakePredictor()

    monkeypatch.setattr(inference, "from_env", slow_load)
    server.app.state.predictor = None
    threads = [threading.Thread(target=server.predictor) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(loads) == 1
    server.app.state.predictor = None
