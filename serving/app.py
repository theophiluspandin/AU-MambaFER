"""AU-MambaFER demo server: WebSocket for live camera frames, POST for an uploaded video.

Frames and videos are kept in memory only for the time of one prediction; an uploaded video is
written to a temporary file for decoding and deleted right after. No image content is logged.

Limits for anonymous visitors (all enforced before decoding): frame and video pixel count,
request body size, frames read from a video, concurrent uploads, WebSocket connections,
frame rate, and idle time.

Environment: DEMO_CONFIG, DEMO_CHECKPOINT, DEMO_DATASET (see serving/inference.py), DEMO_V1_DIR
(folder with the AU-MambaFER v1 checkpoints listed in serving/v1_models.json), DEMO_MAIN_LABEL,
DEMO_MAX_CONNECTIONS (default 8), DEMO_MAX_FPS (default 15), DEMO_STRIDE (frames between two
predictions, default 8).
"""

from __future__ import annotations

import asyncio
import io
import math
import os
import tempfile
import threading
import time
from collections import deque
from pathlib import Path
from typing import Annotated

import cv2
import numpy as np
from fastapi import (
    FastAPI,
    File,
    HTTPException,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from aumambafer.data.sampling import uniform_indices

STATIC = Path(__file__).parent / "static"
MAX_CONNECTIONS = int(os.environ.get("DEMO_MAX_CONNECTIONS", "8"))
MAX_FPS = float(os.environ.get("DEMO_MAX_FPS", "15"))
STRIDE = int(os.environ.get("DEMO_STRIDE", "8"))
IDLE_TIMEOUT_S = 30.0
MAX_FRAME_BYTES = 300_000
MAX_PIXELS = 1920 * 1080  # per frame, checked from the header before decoding
MAX_UPLOAD_BYTES = 30_000_000
MAX_UPLOAD_FRAMES = 900  # frames scanned in a video; only the sampled ones are kept
MAX_SIDE = 640  # kept frames are downscaled to this longest side
SEG_SECONDS = 2.0  # expression timeline: one prediction per ~2 s segment
MAX_SEGMENTS = 20

app = FastAPI(title="AU-MambaFER demo", docs_url=None, redoc_url=None)


class FreshStatic(StaticFiles):
    """Static files the browser must revalidate (ETag, 304 if unchanged). Without a Cache-Control
    header browsers keep an old app.js or style.css for days after a deploy."""

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


app.mount("/static", FreshStatic(directory=STATIC), name="static")
app.state.predictor = None
app.state.hub = None
app.state.connections = 0
UPLOADS = asyncio.Semaphore(2)
EXPLAIN = asyncio.Lock()  # one explanation at a time server-wide (backward pass, ~5 GB VRAM)
EXPLAIN_EVERY_S = 5.0  # per WebSocket connection
NO_EXPLAIN = "explanations are available for the main model only"


_LOAD = (
    threading.Lock()
)  # /health runs in a thread pool: without it each call loads the model again


def predictor():
    if app.state.predictor is None:
        with _LOAD:
            if app.state.predictor is None:
                from serving.inference import from_env

                app.state.predictor = from_env()
    return app.state.predictor


def hub():
    if app.state.hub is None:
        main = predictor()
        with _LOAD:
            if app.state.hub is None:
                from serving.inference import hub_from_env

                app.state.hub = hub_from_env(main)
    return app.state.hub


def known(model_id: str | None) -> bool:
    return model_id in (None, "", "main") or model_id in hub().v1


async def resolve(model_id: str | None):
    """Predictor for a model id, or None for an unknown id; loads a v1 model off the event loop."""
    return await asyncio.to_thread(hub().get, model_id) if known(model_id) else None


def _shrink(rgb: np.ndarray) -> np.ndarray:
    scale = MAX_SIDE / max(rgb.shape[:2])
    if scale >= 1:
        return rgb
    size = (round(rgb.shape[1] * scale), round(rgb.shape[0] * scale))
    return cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)


def decode_jpeg(data: bytes) -> np.ndarray | None:
    """RGB frame, or None for undecodable or oversized images (size read from the header)."""
    try:
        with Image.open(io.BytesIO(data)) as im:
            width, height = im.size
    except Exception:  # noqa: BLE001 - any unreadable header is a rejected frame
        return None
    if width * height > MAX_PIXELS:
        return None
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    return None if img is None else _shrink(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


def read_video(path: str, num_frames: int) -> np.ndarray | None:
    """Uniformly sampled RGB frames of a video; holds at most `num_frames` decoded frames."""
    cap = cv2.VideoCapture(path)
    try:
        w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        total = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), MAX_UPLOAD_FRAMES)
        if total <= 0 or w * h <= 0 or w * h > MAX_PIXELS:
            return None
        keep = set(uniform_indices(total, num_frames).tolist())
        frames = {}
        for i in range(total):
            if not cap.grab():
                break
            if i in keep:
                ok, frame = cap.retrieve()
                if ok:
                    frames[i] = _shrink(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    if not frames:
        return None
    # indices may repeat for short clips; frames past a truncated end reuse the last one read
    last = max(frames)
    picked = uniform_indices(total, num_frames)
    return np.stack([frames.get(int(i), frames[last]) for i in picked])


def read_video_segments(path: str, num_frames: int):
    """Expression timeline: split the first MAX_UPLOAD_FRAMES frames into segments of about
    SEG_SECONDS (at most MAX_SEGMENTS) and keep `num_frames` uniformly sampled frames of each.
    Returns (segments [n][num_frames, H, W, 3], [(start_s, end_s)]) or None."""
    cap = cv2.VideoCapture(path)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        total = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), MAX_UPLOAD_FRAMES)
        if total < num_frames or w * h <= 0 or w * h > MAX_PIXELS:
            return None
        seg_len = max(num_frames, int(round(SEG_SECONDS * fps)), -(-total // MAX_SEGMENTS))
        bounds = [(a, min(a + seg_len, total)) for a in range(0, total, seg_len)]
        bounds = [(a, b) for a, b in bounds if b - a >= num_frames // 2]
        picks = [a + uniform_indices(b - a, num_frames) for a, b in bounds]
        need = {int(i) for p in picks for i in p}
        kept: dict[int, np.ndarray] = {}
        for i in range(total):
            if not cap.grab():
                break
            if i in need:
                ok, frame = cap.retrieve()
                if ok:
                    kept[i] = _shrink(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    if not kept:
        return None
    last = max(kept)
    segments = [np.stack([kept.get(int(i), kept[last]) for i in p]) for p in picks]
    times = [(round(a / fps, 2), round(b / fps, 2)) for a, b in bounds]
    return segments, times


class UploadSizeLimit:
    """ASGI middleware: answer 411/413 from the headers of an upload request, before any body
    byte is read (FastAPI parses form bodies before running dependencies)."""

    def __init__(self, app, path: str = "/predict-video", limit: int = MAX_UPLOAD_BYTES + 100_000):
        self.app, self.path, self.limit = app, path, limit

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["path"] == self.path and scope["method"] == "POST":
            headers = dict(scope["headers"])
            length = headers.get(b"content-length", b"")
            status = 411 if not length.isdigit() else 413 if int(length) > self.limit else 0
            if status:
                body = (
                    b'{"detail": "Content-Length required"}'
                    if status == 411
                    else (b'{"detail": "video larger than 30 MB"}')
                )
                await send(
                    {
                        "type": "http.response.start",
                        "status": status,
                        "headers": [
                            (b"content-type", b"application/json"),
                            (b"connection", b"close"),
                        ],
                    }
                )
                await send({"type": "http.response.body", "body": body})
                return
        await self.app(scope, receive, send)


app.add_middleware(UploadSizeLimit)


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/sw.js")
def service_worker():
    """At the root so its scope covers the whole site (PWA); never cached by the browser."""
    return FileResponse(
        STATIC / "sw.js", media_type="text/javascript", headers={"Cache-Control": "no-cache"}
    )


@app.get("/manifest.webmanifest")
def manifest():
    return FileResponse(STATIC / "manifest.webmanifest", media_type="application/manifest+json")


@app.get("/health")
def health():
    p = predictor()
    return {
        "status": "ok",
        "model_loaded": p.ready,
        "classes": p.classes,
        "num_frames": p.num_frames,
        "connections": app.state.connections,
        "max_connections": MAX_CONNECTIONS,
    }


@app.get("/models")
def models():
    return {"models": hub().options()}


@app.websocket("/ws")
async def ws(socket: WebSocket, model: str | None = None):
    if app.state.connections >= MAX_CONNECTIONS:
        await socket.close(code=1013, reason="server busy, try again later")
        return
    await socket.accept()
    app.state.connections += 1
    frames: deque[np.ndarray] = deque()
    since_last, last_t, last_explain = 0, -math.inf, -math.inf  # monotonic() is small after boot
    try:
        if not known(model):
            await socket.close(code=1008, reason="unknown model")
            return
        if not hub().is_loaded(model):
            await socket.send_json({"loading": model})
        p = await resolve(model)
        frames = deque(maxlen=p.num_frames)
        if not p.ready:
            await socket.send_json({"error": "model not loaded"})
        while True:
            try:
                msg = await asyncio.wait_for(socket.receive(), IDLE_TIMEOUT_S)
            except asyncio.TimeoutError:
                await socket.close(code=1000, reason="idle for 30 s")
                break
            if msg["type"] == "websocket.disconnect":
                break
            now = time.monotonic()
            if msg.get("text") == "explain":
                if not getattr(p, "can_explain", True):
                    await socket.send_json({"explain_error": NO_EXPLAIN})
                elif not p.ready or len(frames) < p.num_frames:
                    await socket.send_json({"explain_error": "not enough frames yet"})
                elif now - last_explain < EXPLAIN_EVERY_S or EXPLAIN.locked():
                    await socket.send_json({"explain_error": "busy, try again in a few seconds"})
                else:
                    last_explain = now
                    clip = np.stack(list(frames))
                    async with EXPLAIN:
                        out = await asyncio.to_thread(p.explain, clip)
                    await socket.send_json({"explain": out})
                continue
            data = msg.get("bytes")
            if not data:
                continue
            if len(data) > MAX_FRAME_BYTES or now - last_t < 1.0 / MAX_FPS:
                continue  # oversized or above the rate limit: dropped silently
            last_t = now
            img = decode_jpeg(data)
            if img is None:
                continue
            frames.append(img)
            since_last += 1
            if p.ready and len(frames) == p.num_frames and since_last >= STRIDE:
                since_last = 0
                clip = np.stack(list(frames))
                t0 = time.perf_counter()
                out = await asyncio.to_thread(p.predict, clip)
                out["latency_ms"] = round(1000 * (time.perf_counter() - t0), 1)
                await socket.send_json(out)
            elif len(frames) < p.num_frames:
                await socket.send_json({"buffering": len(frames), "of": p.num_frames})
    except WebSocketDisconnect:
        pass
    finally:
        app.state.connections -= 1
        frames.clear()


@app.post("/predict-video")
async def predict_video(
    file: Annotated[UploadFile, File()],
    explain: bool = False,
    timeline: bool = False,
    model: str | None = None,
):
    p = await resolve(model)
    if p is None:
        raise HTTPException(404, "unknown model")
    if not p.ready:
        raise HTTPException(503, "model not loaded")
    if UPLOADS.locked():
        raise HTTPException(429, "too many uploads in progress, try again shortly")
    async with UPLOADS:
        data = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "video larger than 30 MB")
        suffix = Path(file.filename or "v.mp4").suffix[:8]
        # OpenCV needs a path; the temporary file is deleted when the block ends.
        with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
            tmp.write(data)
            tmp.flush()
            del data
            frames = await asyncio.to_thread(read_video, tmp.name, p.num_frames)
            segs = (
                await asyncio.to_thread(read_video_segments, tmp.name, p.num_frames)
                if timeline
                else None
            )
        if frames is None:
            raise HTTPException(422, "could not decode the video (or larger than 1920x1080)")
        out = await asyncio.to_thread(p.predict, frames)
        if segs is not None:
            segments, times = segs
            preds = [await asyncio.to_thread(p.predict, seg) for seg in segments]
            out["timeline"] = [
                {"start": a, "end": b, "label": r["label"], "probs": r["probs"]}
                for (a, b), r in zip(times, preds, strict=True)
            ]
            mean = {c: round(sum(r["probs"][c] for r in preds) / len(preds), 4) for c in p.classes}
            out["overall"] = {"label": max(mean, key=mean.get), "probs": mean}
        if explain:
            if not getattr(p, "can_explain", True):
                out["explain_error"] = NO_EXPLAIN
            elif EXPLAIN.locked():
                out["explain_error"] = "busy, try again in a few seconds"
            else:
                async with EXPLAIN:
                    out["explain"] = await asyncio.to_thread(p.explain, frames)
        return out
