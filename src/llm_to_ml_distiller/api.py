"""Serving API: answer locally when confident, otherwise escalate or abstain."""

import hmac
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import anthropic
from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, Field

from . import agents
from .classifier import Classifier, Prediction
from .config import Settings
from .llm import LLM, BudgetExceeded, ClaudeLLM, Ledger

log = logging.getLogger("llm_to_ml_distiller.api")


class ClassifyRequest(BaseModel):
    text: str = Field(min_length=1)


class BatchRequest(BaseModel):
    texts: list[str] = Field(min_length=1)


class ClassifyResponse(BaseModel):
    label: str | None
    suggested_label: str
    confidence: float
    source: str  # "model", "llm", or "abstained"
    model_version: str
    latency_ms: float


class BatchItem(BaseModel):
    label: str | None
    suggested_label: str
    confidence: float
    source: str


class BatchResponse(BaseModel):
    items: list[BatchItem]
    model_version: str
    latency_ms: float


def create_app(settings: Settings | None = None, llm: LLM | None = None) -> FastAPI:
    settings = settings or Settings()
    if (settings.escalate or settings.require_api_key) and not settings.api_key:
        raise RuntimeError("DISTILLER_API_KEY must be set when escalation or auth is enabled.")
    runtime: dict = {}
    # Per-process and reset on restart, so set a provider-side spend limit for a durable cap.
    ledger = Ledger(settings.serve_max_usd)

    registry = CollectorRegistry()
    requests_total = Counter(
        "distiller_classifications_total", "Classifications by source.", ["source"],
        registry=registry,
    )
    latency = Histogram(
        "distiller_request_seconds", "Classification request latency.", registry=registry
    )
    Gauge(
        "distiller_llm_spend_usd", "LLM spend by this process.", registry=registry
    ).set_function(lambda: ledger.spent)

    # Exported so replicas can be aggregated; /v1/drift covers only this process.
    confidence_seen = Histogram(
        "distiller_prediction_confidence", "Model confidence per prediction.",
        buckets=[round(step / 10, 1) for step in range(1, 11)], registry=registry,
    )
    labels_seen = Counter(
        "distiller_predicted_label_total", "Model's top label per prediction.", ["label"],
        registry=registry,
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        logging.basicConfig(level=logging.INFO, format="%(message)s")
        classifier = Classifier.try_load(settings.registry_dir)
        runtime["classifier"] = classifier
        runtime["llm"] = llm or (ClaudeLLM() if settings.escalate else None)
        if classifier is not None:
            classifier.predict("warmup")  # load the encoder before the first real request
            runtime["monitor"] = classifier.drift_monitor()
        yield

    app = FastAPI(title="LLM-to-ML Distiller", lifespan=lifespan)

    @app.middleware("http")
    async def request_log(request: Request, call_next):
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        started = time.perf_counter()
        response = await call_next(request)
        response.headers["x-request-id"] = request_id
        # Request bodies are deliberately never logged: they may contain customer data.
        log.info(
            json.dumps(
                {
                    "request_id": request_id,
                    "method": request.method,
                    "path": request.url.path,
                    "status": response.status_code,
                    "ms": round((time.perf_counter() - started) * 1000, 2),
                }
            )
        )
        return response

    def key_matches(key: str | None) -> bool:
        return bool(settings.api_key and key and hmac.compare_digest(key, settings.api_key))

    def authorize(x_api_key: str | None = Header(default=None)) -> str | None:
        if settings.require_api_key and not key_matches(x_api_key):
            raise HTTPException(401, "Invalid or missing API key.")
        return x_api_key

    def get_classifier() -> Classifier:
        classifier = runtime.get("classifier")
        if classifier is None:
            raise HTTPException(503, "No model has been promoted.")
        return classifier

    def check_length(text: str) -> None:
        if len(text) > settings.max_text_chars:
            raise HTTPException(413, f"Text exceeds {settings.max_text_chars} characters.")

    def escalate(text: str, manifest: dict) -> str | None:
        try:
            labels, _ = agents.label_items(
                runtime["llm"], ledger, settings, manifest["spec"], [(0, text)], retries=0
            )
        except (BudgetExceeded, anthropic.APIError) as error:
            log.warning(json.dumps({"event": "escalation_failed", "error": type(error).__name__}))
            return None
        return labels[0]["label"] if 0 in labels else None

    def source_of(prediction: Prediction) -> str:
        return "model" if prediction.answered else "abstained"

    def record_drift(prediction: Prediction) -> None:
        runtime["monitor"].observe(prediction.confidence, prediction.suggested_label)
        confidence_seen.observe(prediction.confidence)
        labels_seen.labels(label=prediction.suggested_label).inc()

    def blank_to_422(text: str) -> None:
        if not text.strip():
            raise HTTPException(422, "Text must not be blank.")

    @app.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok", "model_loaded": runtime.get("classifier") is not None}

    @app.get("/readyz")
    def readyz() -> dict:
        get_classifier()
        return {"status": "ready"}

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    @app.get("/v1/model")
    def model_info(classifier: Classifier = Depends(get_classifier)) -> dict:
        return {key: value for key, value in classifier.manifest.items() if key != "spec"}

    @app.get("/v1/drift")
    def drift(classifier: Classifier = Depends(get_classifier)) -> dict:
        return runtime["monitor"].report()

    @app.get("/v1/stats")
    def stats() -> dict:
        counts = {
            sample.labels["source"]: int(sample.value)
            for family in requests_total.collect()
            for sample in family.samples
            if sample.name.endswith("_total")
        }
        return {"requests": counts, "llm_spend_usd": ledger.spent}

    @app.post("/v1/classify", response_model=ClassifyResponse)
    def classify(
        request: ClassifyRequest,
        key: str | None = Depends(authorize),
        classifier: Classifier = Depends(get_classifier),
    ) -> ClassifyResponse:
        check_length(request.text)
        blank_to_422(request.text)
        started = time.perf_counter()
        prediction = classifier.predict(request.text)
        record_drift(prediction)
        label, source = prediction.label, source_of(prediction)
        if not prediction.answered and settings.escalate and key_matches(key):
            escalated = escalate(request.text, classifier.manifest)
            if escalated is not None:
                label, source = escalated, "llm"
        requests_total.labels(source=source).inc()
        elapsed = time.perf_counter() - started
        latency.observe(elapsed)
        return ClassifyResponse(
            label=label,
            suggested_label=prediction.suggested_label,
            confidence=prediction.confidence,
            source=source,
            model_version=classifier.version,
            latency_ms=round(elapsed * 1000, 2),
        )

    @app.post("/v1/classify/batch", response_model=BatchResponse)
    def classify_batch(
        request: BatchRequest,
        _: str | None = Depends(authorize),
        classifier: Classifier = Depends(get_classifier),
    ) -> BatchResponse:
        """Batches never escalate, so one request cannot trigger many paid LLM calls."""
        if len(request.texts) > settings.max_batch_size:
            raise HTTPException(413, f"Batch exceeds {settings.max_batch_size} items.")
        for text in request.texts:
            check_length(text)
            blank_to_422(text)
        started = time.perf_counter()
        predictions = classifier.predict_batch(request.texts)
        for prediction in predictions:
            record_drift(prediction)
            requests_total.labels(source=source_of(prediction)).inc()
        elapsed = time.perf_counter() - started
        latency.observe(elapsed)
        return BatchResponse(
            items=[
                BatchItem(
                    label=p.label,
                    suggested_label=p.suggested_label,
                    confidence=p.confidence,
                    source=source_of(p),
                )
                for p in predictions
            ],
            model_version=classifier.version,
            latency_ms=round(elapsed * 1000, 2),
        )

    return app


def _factory() -> FastAPI:
    return create_app()


app = _factory()
