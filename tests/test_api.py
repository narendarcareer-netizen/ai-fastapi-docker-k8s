import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def client():
    # Entering the context manager runs the lifespan handler (model load).
    with TestClient(app) as c:
        yield c


def test_root_reports_model(client):
    r = client.get("/")
    assert r.status_code == 200
    assert r.json()["model_ready"] is True


def test_root_lists_version_endpoint(client):
    # /version must be discoverable from the root endpoint list
    endpoints = client.get("/").json()["endpoints"]
    assert "/version" in endpoints
    assert "/metrics" in endpoints


def test_version_reports_service_and_model(client):
    r = client.get("/version")
    assert r.status_code == 200
    body = r.json()
    assert body["service"] == "ai-inference-service"
    assert body["service_version"]
    assert body["model_version"] == "sentiment-tfidf-lr-v1"
    assert body["model_ready"] is True
    assert body["uptime_seconds"] >= 0


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_ready(client):
    r = client.get("/ready")
    assert r.status_code == 200
    assert r.json()["status"] == "ready"


def test_predict_positive(client):
    r = client.post("/predict", json={"text": "I love this product, it works perfectly"})
    assert r.status_code == 200
    body = r.json()
    assert body["label"] == "positive"
    assert body["confidence"] > 0.5
    assert body["model_version"] == "sentiment-tfidf-lr-v1"


def test_predict_negative(client):
    r = client.post("/predict", json={"text": "Terrible quality, broke after one day"})
    assert r.status_code == 200
    assert r.json()["label"] == "negative"


def test_predict_rejects_empty_text(client):
    r = client.post("/predict", json={"text": ""})
    assert r.status_code == 422


def test_predict_rejects_whitespace_only_text(client):
    r = client.post("/predict", json={"text": "   "})
    assert r.status_code == 422


def test_explain_rejects_whitespace_only_text(client):
    r = client.post("/predict/explain", json={"text": " \t "})
    assert r.status_code == 422


def test_predict_batch(client):
    r = client.post(
        "/predict/batch",
        json={"texts": ["Great quality, very happy", "Worst purchase ever"]},
    )
    assert r.status_code == 200
    labels = [item["label"] for item in r.json()["results"]]
    assert labels == ["positive", "negative"]


def test_predict_batch_rejects_empty_list(client):
    r = client.post("/predict/batch", json={"texts": []})
    assert r.status_code == 422


def test_predict_batch_rejects_whitespace_item(client):
    r = client.post("/predict/batch", json={"texts": ["Great quality", "   "]})
    assert r.status_code == 422


def test_predict_batch_rejects_too_many_items(client):
    r = client.post("/predict/batch", json={"texts": ["Great quality"] * 101})
    assert r.status_code == 422


def test_predict_batch_rejects_oversized_item(client):
    # per-item cap must match single /predict (2000 chars)
    r = client.post("/predict/batch", json={"texts": ["Great quality", "great " * 400]})
    assert r.status_code == 422


def test_predict_batch_accepts_max_items(client):
    r = client.post("/predict/batch", json={"texts": ["Great quality, very happy"] * 100})
    assert r.status_code == 200
    assert len(r.json()["results"]) == 100


def test_predict_rejects_oversized_text(client):
    r = client.post("/predict", json={"text": "great " * 400})
    assert r.status_code == 422


def test_metrics_exposes_prometheus_counters(client):
    client.post("/predict", json={"text": "Works like a charm"})
    r = client.get("/metrics")
    assert r.status_code == 200
    assert "http_requests_total" in r.text
    assert "predict_latency_seconds" in r.text


def test_predictions_total_counts_by_label(client):
    # label mix is a cheap drift signal — it has to be counted per label
    def count(label: str) -> float:
        for line in client.get("/metrics").text.splitlines():
            if line.startswith(f'predictions_total{{label="{label}"}}'):
                return float(line.rsplit(" ", 1)[1])
        return 0.0

    before_pos, before_neg = count("positive"), count("negative")
    client.post("/predict", json={"text": "I love this product, it works perfectly"})
    client.post("/predict/batch", json={"texts": ["Terrible quality, broke after one day"]})
    client.post("/predict/explain", json={"text": "I love this product, it works perfectly"})
    assert count("positive") == before_pos + 2
    assert count("negative") == before_neg + 1


def test_predict_confidence_histogram_counts(client):
    # confidence is the second drift signal after label share
    def count(label: str) -> float:
        for line in client.get("/metrics").text.splitlines():
            if line.startswith(f'predict_confidence_count{{label="{label}"}}'):
                return float(line.rsplit(" ", 1)[1])
        return 0.0

    before = count("positive")
    client.post("/predict", json={"text": "I love this product, it works perfectly"})
    assert count("positive") == before + 1
    assert "predict_confidence_bucket" in client.get("/metrics").text


def test_batch_size_histogram_tracks_items(client):
    def value(suffix: str) -> float:
        for line in client.get("/metrics").text.splitlines():
            if line.startswith(f"predict_batch_size_{suffix} "):
                return float(line.rsplit(" ", 1)[1])
        return 0.0

    before_count, before_sum = value("count"), value("sum")
    client.post(
        "/predict/batch",
        json={"texts": ["Great quality", "Worst purchase ever", "Works like a charm"]},
    )
    assert value("count") == before_count + 1
    assert value("sum") == before_sum + 3


def test_text_length_histogram_tracks_inputs(client):
    # input length is the third drift signal (after label share, confidence)
    def value(suffix: str) -> float:
        for line in client.get("/metrics").text.splitlines():
            if line.startswith(f"predict_text_length_chars_{suffix} "):
                return float(line.rsplit(" ", 1)[1])
        return 0.0

    before_count, before_sum = value("count"), value("sum")
    client.post("/predict", json={"text": "Works like a charm"})  # 18 chars
    client.post("/predict/batch", json={"texts": ["Great quality", "Worst purchase ever"]})
    assert value("count") == before_count + 3
    assert value("sum") == before_sum + 18 + 13 + 19


def test_explain_observes_predict_latency(client):
    # explain must observe the same latency histogram as /predict
    def count() -> float:
        for line in client.get("/metrics").text.splitlines():
            if line.startswith("predict_latency_seconds_count "):
                return float(line.rsplit(" ", 1)[1])
        return 0.0

    before = count()
    client.post("/predict/explain", json={"text": "I love this product"})
    assert count() == before + 1


def test_explain_returns_top_tokens(client):
    r = client.post(
        "/predict/explain",
        json={"text": "I love this product, it works perfectly"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["label"] == "positive"
    assert body["top_tokens"], "expected at least one contributing token"
    assert all(t["contribution"] > 0 for t in body["top_tokens"])


def test_explain_reports_latency_like_predict(client):
    # explain returns latency_ms like /predict does
    r = client.post(
        "/predict/explain",
        json={"text": "I love this product, it works perfectly"},
    )
    assert r.status_code == 200
    assert r.json()["latency_ms"] >= 0


def test_explain_top_k_limits_tokens(client):
    payload = {"text": "I love this product, it works perfectly"}
    r = client.post("/predict/explain?top_k=1", json=payload)
    assert r.status_code == 200
    assert len(r.json()["top_tokens"]) == 1
    r = client.post("/predict/explain?top_k=2", json=payload)
    assert len(r.json()["top_tokens"]) == 2
    # default stays at most 5
    r = client.post("/predict/explain", json=payload)
    assert 1 <= len(r.json()["top_tokens"]) <= 5


def test_explain_rejects_out_of_range_top_k(client):
    payload = {"text": "I love this product"}
    assert client.post("/predict/explain?top_k=0", json=payload).status_code == 422
    assert client.post("/predict/explain?top_k=21", json=payload).status_code == 422
    assert client.post("/predict/explain?top_k=-1", json=payload).status_code == 422


def test_explain_negative_tokens(client):
    r = client.post(
        "/predict/explain",
        json={"text": "Terrible quality, broke after one day"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["label"] == "negative"
    assert body["top_tokens"]


def test_explain_unknown_words_returns_no_tokens(client):
    # text with no vocabulary overlap scores off the intercept alone:
    # the label is a coin flip (~0.5 confidence) and explain has no
    # tokens to blame. Pin that so it stays honest, not confident.
    r = client.post("/predict/explain", json={"text": "xyzzy plugh"})
    assert r.status_code == 200
    body = r.json()
    assert body["top_tokens"] == []
    assert 0.49 < body["confidence"] < 0.51


def test_model_info(client):
    r = client.get("/model/info")
    assert r.status_code == 200
    body = r.json()
    assert body["model_version"] == "sentiment-tfidf-lr-v1"
    assert body["ready"] is True
    assert body["labels"] == ["negative", "positive"]
    assert body["train_samples"] > 0
    assert body["vocabulary_size"] > 0


def test_request_id_header_present(client):
    r = client.get("/health")
    assert r.headers.get("X-Request-ID")


def test_request_id_echoed_when_provided(client):
    r = client.get("/health", headers={"X-Request-ID": "test-123"})
    assert r.headers["X-Request-ID"] == "test-123"


def test_request_id_with_dots_and_underscores_echoed(client):
    r = client.get("/health", headers={"X-Request-ID": "req_2026.12-17"})
    assert r.headers["X-Request-ID"] == "req_2026.12-17"


def test_malformed_request_id_is_replaced(client):
    # junk ids must not be echoed into logs/headers — a fresh uuid
    # (32 hex chars) takes their place
    for junk in ["has spaces in it", "slash/and?query", "x" * 200]:
        r = client.get("/health", headers={"X-Request-ID": junk})
        echoed = r.headers["X-Request-ID"]
        assert echoed != junk
        assert len(echoed) == 32
        int(echoed, 16)  # parses as hex, i.e. a uuid4 hex digest


def test_predict_endpoints_echo_model_version_header(client):
    # rollout checks shouldn't have to parse the body for the model version
    for path, payload in [
        ("/predict", {"text": "I love this product"}),
        ("/predict/batch", {"texts": ["I love this product"]}),
        ("/predict/explain", {"text": "I love this product"}),
    ]:
        r = client.post(path, json=payload)
        assert r.status_code == 200
        assert r.headers["X-Model-Version"] == "sentiment-tfidf-lr-v1"


def test_predict_errors_total_counts_model_not_ready(client):
    # model-not-ready 503s must show up in metrics, not look like zero
    # traffic. ready is a property over the pipeline, so unload by
    # clearing it (and restore it — the fixture is module-scoped).
    import app.main as main_module

    def errors(endpoint: str) -> float:
        for line in client.get("/metrics").text.splitlines():
            if line.startswith(f'predict_errors_total{{endpoint="{endpoint}"}}'):
                return float(line.rsplit(" ", 1)[1])
        return 0.0

    pipeline = main_module.model._pipeline
    try:
        main_module.model._pipeline = None
        assert client.get("/ready").status_code == 503
        before = {
            e: errors(e)
            for e in ("/predict", "/predict/batch", "/predict/explain")
        }
        assert client.post("/predict", json={"text": "hi"}).status_code == 503
        assert client.post("/predict/batch", json={"texts": ["hi"]}).status_code == 503
        assert client.post("/predict/explain", json={"text": "hi"}).status_code == 503
        for endpoint, value in before.items():
            assert errors(endpoint) == value + 1
    finally:
        main_module.model._pipeline = pipeline


def test_model_ready_gauge_reports_loaded(client):
    text = client.get("/metrics").text
    assert "model_ready 1.0" in text


def test_http_requests_total_uses_route_template_not_raw_path(client):
    # raw paths as label values would let a 404 scan mint unbounded series
    assert client.get("/definitely-not-a-route-xyz").status_code == 404
    text = client.get("/metrics").text
    assert 'endpoint="/definitely-not-a-route-xyz"' not in text
    assert 'endpoint="unmatched"' in text
    assert 'endpoint="/health"' in text  # real routes keep their template


def test_http_duration_histogram_uses_route_template(client):
    # one duration series per route template, unmatched collapsed
    def count(endpoint: str) -> float:
        for line in client.get("/metrics").text.splitlines():
            if line.startswith(
                f'http_request_duration_seconds_count{{endpoint="{endpoint}"}}'
            ):
                return float(line.rsplit(" ", 1)[1])
        return 0.0

    before_health = count("/health")
    client.get("/health")
    assert count("/health") == before_health + 1
    before_unmatched = count("unmatched")
    client.get("/another-made-up-path-xyz")
    assert count("unmatched") == before_unmatched + 1
    assert "http_request_duration_seconds_bucket" in client.get("/metrics").text


def test_inflight_gauge_returns_to_zero(client):
    # during the scrape the only in-flight request is the scrape itself
    # (gauge 1.0); afterwards the finally-block must bring it back to 0
    from app.main import INFLIGHT_REQUESTS

    client.post("/predict", json={"text": "Works like a charm"})
    text = client.get("/metrics").text
    for line in text.splitlines():
        if line.startswith("inflight_requests "):
            assert float(line.rsplit(" ", 1)[1]) == 1.0
            break
    else:
        raise AssertionError("inflight_requests series missing from /metrics")
    assert INFLIGHT_REQUESTS._value.get() == 0.0


def test_unhandled_handler_error_is_counted_as_500(monkeypatch):
    # regression: a handler exception must land in metrics as a 500,
    # the gauge must return to 0, and the client still gets a 500
    from prometheus_client import REGISTRY

    from app.main import INFLIGHT_REQUESTS, model

    def boom(text):
        raise RuntimeError("model exploded")

    monkeypatch.setattr(model, "predict", boom)
    labels = {"method": "POST", "endpoint": "/predict", "status": "500"}
    before = REGISTRY.get_sample_value("http_requests_total", labels) or 0.0
    duration_before = (
        REGISTRY.get_sample_value(
            "http_request_duration_seconds_count", {"endpoint": "/predict"}
        )
        or 0.0
    )
    with TestClient(app, raise_server_exceptions=False) as c:
        r = c.post("/predict", json={"text": "anything"})
    assert r.status_code == 500
    assert REGISTRY.get_sample_value("http_requests_total", labels) == before + 1
    assert (
        REGISTRY.get_sample_value(
            "http_request_duration_seconds_count", {"endpoint": "/predict"}
        )
        == duration_before + 1
    )
    assert INFLIGHT_REQUESTS._value.get() == 0.0


def test_batch_response_reports_count_and_total_latency(client):
    # count matches items scored; total covers the per-item times
    r = client.post(
        "/predict/batch",
        json={"texts": ["Great quality", "Worst purchase ever", "Works like a charm"]},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == 3 == len(body["results"])
    # label_counts must tally the per-item labels
    tallied: dict[str, int] = {}
    for item in body["results"]:
        tallied[item["label"]] = tallied.get(item["label"], 0) + 1
    assert body["label_counts"] == tallied
    assert sum(body["label_counts"].values()) == body["count"]
    assert body["total_latency_ms"] >= 0
    assert body["total_latency_ms"] + 1.0 >= sum(
        item["latency_ms"] for item in body["results"]
    )
