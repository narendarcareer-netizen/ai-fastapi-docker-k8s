"""Containerized AI inference service.

A FastAPI app serving a small sentiment model, built to demonstrate the
operational surface of an AI service: health/readiness probes, structured
JSON errors, request metrics in Prometheus format, and graceful behaviour
when the model is not yet loaded.
"""
from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import PlainTextResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field, field_validator

from app.model import MODEL_VERSION, SentimentModel

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("inference")

model = SentimentModel()

SERVICE_VERSION = "1.0.0"
_started_at = time.time()

REQUEST_COUNT = Counter(
    "http_requests_total", "Total HTTP requests", ["method", "endpoint", "status"]
)
HTTP_DURATION = Histogram(
    "http_request_duration_seconds", "HTTP request duration in seconds",
    ["endpoint"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5),
)
PREDICT_LATENCY = Histogram(
    "predict_latency_seconds", "Latency of /predict in seconds",
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
)
PREDICTIONS_TOTAL = Counter(
    "predictions_total", "Predictions served, by predicted label", ["label"]
)
PREDICT_CONFIDENCE = Histogram(
    "predict_confidence", "Prediction confidence by label", ["label"],
    buckets=(0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0),
)
PREDICT_BATCH_SIZE = Histogram(
    "predict_batch_size", "Items per /predict/batch request",
    buckets=(1, 2, 5, 10, 25, 50, 100),
)
PREDICT_TEXT_LENGTH = Histogram(
    "predict_text_length_chars", "Input text length in characters, per prediction",
    buckets=(10, 25, 50, 100, 250, 500, 1000, 2000),
)
MODEL_READY = Gauge(
    "model_ready", "1 when the model is loaded and predictions will succeed, else 0"
)
INFLIGHT_REQUESTS = Gauge(
    "inflight_requests", "Requests currently being served"
)
PREDICT_ERRORS = Counter(
    "predict_errors_total",
    "Prediction requests rejected before inference, by endpoint",
    ["endpoint"],
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    model.load()
    MODEL_READY.set(1 if model.ready else 0)
    yield


app = FastAPI(
    title="ai-inference-service",
    description="Containerized sentiment-classification inference service",
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def request_context(request: Request, call_next):
    """Attach a request id, count the request, and log one line per call."""
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
    started = time.perf_counter()
    # Saturation signal: latency alone cannot distinguish "slow model"
    # from "too many concurrent callers" — in-flight depth can. The
    # finally-block guarantees no leaked increments on handler errors.
    INFLIGHT_REQUESTS.inc()
    try:
        response = await call_next(request)
    except Exception:
        # Unhandled handler error: record it as a 500 here, then
        # re-raise so Starlette's ServerErrorMiddleware still builds
        # the response. Without this branch the code below would hit
        # an unbound `response`, masking the real exception with a
        # NameError and leaving the 500 invisible in metrics — exactly
        # the failures dashboards most need to see.
        route = request.scope.get("route")
        endpoint = route.path if route is not None else "unmatched"
        REQUEST_COUNT.labels(
            method=request.method, endpoint=endpoint, status="500"
        ).inc()
        HTTP_DURATION.labels(endpoint=endpoint).observe(
            time.perf_counter() - started
        )
        logger.exception(
            "request_id=%s method=%s path=%s unhandled handler error",
            request_id, request.method, request.url.path,
        )
        raise
    finally:
        INFLIGHT_REQUESTS.dec()
    latency_ms = round((time.perf_counter() - started) * 1000, 2)
    response.headers["X-Request-ID"] = request_id
    # Label by route template, not raw path: a 404 scan (or any
    # client inventing URLs) would otherwise mint a new Prometheus
    # series per path and blow up cardinality. Unmatched requests
    # collapse into one "unmatched" series.
    route = request.scope.get("route")
    endpoint = route.path if route is not None else "unmatched"
    REQUEST_COUNT.labels(
        method=request.method,
        endpoint=endpoint,
        status=str(response.status_code),
    ).inc()
    # General per-route latency (complements predict_latency_seconds,
    # which only covers inference): the RED duration signal for
    # dashboards and the same alerts the other portfolio services use.
    HTTP_DURATION.labels(endpoint=endpoint).observe(
        (time.perf_counter() - started)
    )
    logger.info(
        "request_id=%s method=%s path=%s status=%s latency_ms=%s",
        request_id, request.method, request.url.path,
        response.status_code, latency_ms,
    )
    return response


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000, description="Text to classify")

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls, value: str) -> str:
        # min_length=1 alone lets whitespace-only strings through, which
        # the model then "classifies" from an empty feature vector.
        # /predict/batch already rejects blank items — match it here.
        if not value.strip():
            raise ValueError("text must not be blank")
        return value


class PredictResponse(BaseModel):
    label: str
    confidence: float
    model_version: str
    latency_ms: float


class BatchPredictRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=100)

    @field_validator("texts")
    @classmethod
    def items_must_be_valid(cls, values: list[str]) -> list[str]:
        # Same per-item rules as single /predict (non-blank, 2000-char
        # cap). Validating here keeps the handler free of manual checks
        # and gives clients one consistent 422 shape.
        for value in values:
            if not value.strip():
                raise ValueError("batch items must not be empty")
            if len(value) > 2000:
                raise ValueError("batch items must be at most 2000 characters")
        return values


class BatchPredictResponse(BaseModel):
    results: list[PredictResponse]
    # Batch-level summary so clients do not have to re-derive it from
    # per-item results: how many items were scored, the label mix, and
    # the wall-clock cost of the whole batch (the number a caller's
    # timeout cares about).
    count: int
    label_counts: dict[str, int]
    total_latency_ms: float


class ExplainResponse(BaseModel):
    label: str
    confidence: float
    top_tokens: list[dict]
    model_version: str
    latency_ms: float


class ModelInfoResponse(BaseModel):
    model_version: str
    ready: bool
    labels: list[str]
    train_samples: int
    train_seconds: float
    vocabulary_size: int
    classifier: str


@app.get("/")
def root():
    return {
        "service": "ai-inference-service",
        "model": MODEL_VERSION,
        "model_ready": model.ready,
        "endpoints": ["/health", "/ready", "/version", "/model/info", "/predict", "/predict/batch", "/predict/explain", "/metrics"],
    }


@app.get("/version")
def version():
    """Build/version identity for rollout checks: which service build
    and which model this pod is actually running, plus uptime."""
    return {
        "service": "ai-inference-service",
        "service_version": SERVICE_VERSION,
        "model_version": MODEL_VERSION,
        "model_ready": model.ready,
        "uptime_seconds": round(time.time() - _started_at, 1),
    }


@app.get("/health")
def health():
    """Liveness probe: the process is up. Does not check the model."""
    return {"status": "ok"}


@app.get("/ready")
def ready():
    """Readiness probe: the model is loaded and predictions will succeed."""
    if not model.ready:
        raise HTTPException(status_code=503, detail="model not loaded")
    return {"status": "ready", "model": MODEL_VERSION}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest, response: Response):
    if not model.ready:
        PREDICT_ERRORS.labels(endpoint="/predict").inc()
        raise HTTPException(status_code=503, detail="model not loaded")
    response.headers["X-Model-Version"] = MODEL_VERSION
    started = time.perf_counter()
    label, confidence = model.predict(req.text)
    latency = time.perf_counter() - started
    PREDICT_LATENCY.observe(latency)
    PREDICT_TEXT_LENGTH.observe(len(req.text))
    PREDICTIONS_TOTAL.labels(label=label).inc()
    PREDICT_CONFIDENCE.labels(label=label).observe(confidence)
    return PredictResponse(
        label=label,
        confidence=round(confidence, 4),
        model_version=MODEL_VERSION,
        latency_ms=round(latency * 1000, 2),
    )


@app.post("/predict/batch", response_model=BatchPredictResponse)
def predict_batch(req: BatchPredictRequest, response: Response):
    if not model.ready:
        PREDICT_ERRORS.labels(endpoint="/predict/batch").inc()
        raise HTTPException(status_code=503, detail="model not loaded")
    response.headers["X-Model-Version"] = MODEL_VERSION
    PREDICT_BATCH_SIZE.observe(len(req.texts))
    batch_started = time.perf_counter()
    results = []
    for text in req.texts:
        started = time.perf_counter()
        label, confidence = model.predict(text)
        latency = time.perf_counter() - started
        PREDICT_LATENCY.observe(latency)
        PREDICT_TEXT_LENGTH.observe(len(text))
        PREDICTIONS_TOTAL.labels(label=label).inc()
        PREDICT_CONFIDENCE.labels(label=label).observe(confidence)
        results.append(
            PredictResponse(
                label=label,
                confidence=round(confidence, 4),
                model_version=MODEL_VERSION,
                latency_ms=round(latency * 1000, 2),
            )
        )
    label_counts: dict[str, int] = {}
    for item in results:
        label_counts[item.label] = label_counts.get(item.label, 0) + 1
    return BatchPredictResponse(
        results=results,
        count=len(results),
        # Sorted keys: deterministic output shape for clients diffing
        # or snapshotting responses.
        label_counts=dict(sorted(label_counts.items())),
        total_latency_ms=round((time.perf_counter() - batch_started) * 1000, 2),
    )


@app.post("/predict/explain", response_model=ExplainResponse)
def predict_explain(req: PredictRequest, response: Response):
    """Like /predict, plus the tokens that drove the decision."""
    if not model.ready:
        PREDICT_ERRORS.labels(endpoint="/predict/explain").inc()
        raise HTTPException(status_code=503, detail="model not loaded")
    response.headers["X-Model-Version"] = MODEL_VERSION
    started = time.perf_counter()
    label, confidence, tokens = model.explain(req.text)
    latency = time.perf_counter() - started
    PREDICT_LATENCY.observe(latency)
    PREDICT_TEXT_LENGTH.observe(len(req.text))
    PREDICTIONS_TOTAL.labels(label=label).inc()
    PREDICT_CONFIDENCE.labels(label=label).observe(confidence)
    return ExplainResponse(
        label=label,
        confidence=round(confidence, 4),
        top_tokens=tokens,
        model_version=MODEL_VERSION,
        latency_ms=round(latency * 1000, 2),
    )


@app.get("/model/info", response_model=ModelInfoResponse)
def model_info():
    """Model metadata: version, labels, training stats, vocabulary size.

    Useful for debugging which model a pod is actually serving and for
    smoke checks after a rollout — no prediction required.
    """
    return ModelInfoResponse(**model.info())


@app.get("/metrics")
def metrics():
    # Refresh at scrape time so the gauge can never drift from the
    # actual model state (e.g. if load() is ever retried at runtime).
    MODEL_READY.set(1 if model.ready else 0)
    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)
