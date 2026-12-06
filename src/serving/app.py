# FastAPI service: /predict, /health, /metrics and the web page at /
#   uvicorn src.serving.app:app --host 0.0.0.0 --port 8000
import asyncio
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional, Union

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from src.common.textnorm import clean_text
from src.serving import metrics as m
from src.serving.explain import DEFAULT_THRESHOLDS, explain, risk_level
from src.serving.feedback import FeedbackStore, save_quietly
from src.serving.model_store import ModelStore
from src.serving.ops import make_router

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))
log = logging.getLogger("serving")

STATIC = Path(__file__).parent / "static"
MAX_CHARS = 5000


def load_thresholds():
    t = dict(DEFAULT_THRESHOLDS)
    try:
        import yaml
        cfg = yaml.safe_load(open("params.yaml", encoding="utf-8")) or {}
        t.update(cfg.get("serving", {}).get("risk_thresholds", {}))
    except Exception:
        pass
    if os.environ.get("RISK_MEDIUM"):
        t["medium"] = float(os.environ["RISK_MEDIUM"])
    if os.environ.get("RISK_HIGH"):
        t["high"] = float(os.environ["RISK_HIGH"])
    return t


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_CHARS)
    explain: bool = True


class FeedbackRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_CHARS)
    predicted_label: Literal["SCAM", "NORMAL"]
    correct_label: Literal["SCAM", "NORMAL"]
    scam_probability: Optional[float] = Field(None, ge=0, le=1)
    model_version: Optional[Union[str, int]] = None


def update_model_gauges(store):
    m.MODEL_LOADED.set(1 if store.ready else 0)
    try:
        m.MODEL_VERSION.set(float(store.version))
    except (TypeError, ValueError):
        m.MODEL_VERSION.set(0)


async def refresh_loop(store, seconds):
    while True:
        await asyncio.sleep(seconds)
        before = store.version
        changed = await asyncio.to_thread(store.refresh_if_changed)
        if changed and store.version != before:
            m.MODEL_RELOADS.inc()
        update_model_gauges(store)


def create_app(store=None, load_on_start=True, feedback_store=None, ops_versions=None, ops_feedback=None):
    store = store or ModelStore()
    feedback_store = feedback_store or FeedbackStore()
    thresholds = load_thresholds()
    refresh_seconds = int(os.environ.get("MODEL_REFRESH_SECONDS", "300"))

    @asynccontextmanager
    async def lifespan(app):
        task = None
        if load_on_start:
            await asyncio.to_thread(store.load)
            update_model_gauges(store)
        if refresh_seconds > 0:
            task = asyncio.create_task(refresh_loop(store, refresh_seconds))
        yield
        if task:
            task.cancel()

    app = FastAPI(title="Scam message detector", version="1.0", lifespan=lifespan)
    app.state.store = store
    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    app.include_router(make_router(store, ops_versions, ops_feedback))

    @app.middleware("http")
    async def track(request: Request, call_next):
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        except Exception:
            m.ERRORS.labels(path=request.url.path).inc()
            raise
        finally:
            route = request.scope.get("route")
            path = route.path if route else "unmatched"
            if path != "/metrics":
                m.REQUESTS.labels(request.method, path, str(status)).inc()
                m.LATENCY.labels(path).observe(time.perf_counter() - start)

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/inbox", include_in_schema=False)
    def inbox():
        return FileResponse(STATIC / "inbox.html")

    @app.get("/ops", include_in_schema=False)
    def ops_page():
        return FileResponse(STATIC / "ops.html")

    @app.get("/health")
    def health():
        return {"status": "ok" if store.ready else "no_model", "model_loaded": store.ready,
                "model_name": store.name, "model_version": store.version, "found_by": store.source,
                "last_error": store.last_error}

    @app.post("/predict")
    def predict(req: PredictRequest):
        pipe, version = store.get()
        if pipe is None:
            raise HTTPException(503, f"model not loaded: {store.last_error or 'still starting'}")
        text = clean_text(req.text)
        if not text:
            raise HTTPException(422, "message is empty")
        prob = float(pipe.predict_proba([text])[0, 1])
        label = "SCAM" if prob >= 0.5 else "NORMAL"
        risk = risk_level(prob, thresholds)
        m.PREDICTIONS.labels(label).inc()
        m.RISK.labels(risk).inc()
        m.PROBABILITY.observe(prob)
        out = {"label": label, "scam_probability": round(prob, 4), "risk_level": risk,
               "model": {"name": store.name, "version": version}}
        if req.explain:
            out["explanation"] = explain(pipe, text)
        return out

    @app.post("/feedback")
    def feedback(req: FeedbackRequest, background: BackgroundTasks):
        # keeps the message with the right label for the next retraining
        text = clean_text(req.text)
        if not text:
            raise HTTPException(422, "message is empty")
        item = {"text": text, "predicted": req.predicted_label, "correct": req.correct_label,
                "probability": req.scam_probability,
                "model_version": None if req.model_version is None else str(req.model_version)}
        background.add_task(save_quietly, feedback_store, item)
        m.FEEDBACK.labels(req.predicted_label, req.correct_label).inc()
        return {"saved": True, "correct_label": req.correct_label}

    @app.post("/reload")
    def reload_model(request: Request):
        token = os.environ.get("RELOAD_TOKEN")
        if token and request.headers.get("x-reload-token") != token:
            raise HTTPException(403, "bad reload token")
        before = store.version
        ok = store.refresh_if_changed() if store.ready else store.load()
        if ok and store.version != before:
            m.MODEL_RELOADS.inc()
        update_model_gauges(store)
        return {"reloaded": bool(ok), "model_version": store.version, "last_error": store.last_error}

    @app.get("/metrics", include_in_schema=False)
    def prometheus():
        return Response(generate_latest(m.REGISTRY), media_type=CONTENT_TYPE_LATEST)

    return app


app = create_app()