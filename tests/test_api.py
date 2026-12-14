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
    # Clients discover the rollout-check endpoint from the root list;
    # /version exists but was missing from it.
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
    # Per-item cap matches single /predict (2000 chars); without it a
    # batch could smuggle in texts the single endpoint would reject.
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
    # Label distribution is the cheapest drift signal a classifier has:
    # a sudden swing in positive/negative share means the input changed.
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
    # A falling mean confidence is the second drift signal after label
    # share: same labels, weaker certainty, means inputs are drifting
    # away from the training distribution.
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
    # Input-length distribution is the third drift signal (after label
    # share and confidence): much longer/shorter texts than training
    # means the input population changed.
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
    # /predict and /predict/batch observe predict_latency_seconds;
    # /predict/explain must too, or explain traffic is invisible in
    # latency dashboards.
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
    # /predict returns latency_ms; /predict/explain must too, so
    # clients can compare the two paths without extra instrumentation.
    r = client.post(
        "/predict/explain",
        json={"text": "I love this product, it works perfectly"},
    )
    assert r.status_code == 200
    assert r.json()["latency_ms"] >= 0


def test_explain_negative_tokens(client):
    r = client.post(
        "/predict/explain",
        json={"text": "Terrible quality, broke after one day"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["label"] == "negative"
    assert body["top_tokens"]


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


def test_predict_endpoints_echo_model_version_header(client):
    # Clients and rollout checks should not have to parse the body to
    # learn which model served a prediction — same header shape the
    # production-ai-platform gateway uses for its serving version.
    for path, payload in [
        ("/predict", {"text": "I love this product"}),
        ("/predict/batch", {"texts": ["I love this product"]}),
        ("/predict/explain", {"text": "I love this product"}),
    ]:
        r = client.post(path, json=payload)
        assert r.status_code == 200
        assert r.headers["X-Model-Version"] == "sentiment-tfidf-lr-v1"


def test_predict_errors_total_counts_model_not_ready(client):
    # A 503 because the model is not loaded must show up in metrics,
    # or a failed rollout looks like zero traffic instead of errors.
    # ready is a property over the pipeline, so unload by clearing it
    # (and restore it — the client fixture is module-scoped).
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
    # Dashboards/alerts should see model load state in /metrics
    # without having to scrape the /ready endpoint.
    text = client.get("/metrics").text
    assert "model_ready 1.0" in text


def test_http_requests_total_uses_route_template_not_raw_path(client):
    # Raw paths as label values let any 404 scan mint unbounded
    # Prometheus series; unmatched paths must collapse to "unmatched".
    assert client.get("/definitely-not-a-route-xyz").status_code == 404
    text = client.get("/metrics").text
    assert 'endpoint="/definitely-not-a-route-xyz"' not in text
    assert 'endpoint="unmatched"' in text
    assert 'endpoint="/health"' in text  # real routes keep their template


def test_http_duration_histogram_uses_route_template(client):
    # The general RED duration signal: one series per route template,
    # with unmatched requests collapsing like the counter.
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
    # Saturation signal with no leaked increments: during the scrape
    # the only in-flight request is the scrape itself (gauge 1.0),
    # and once it completes the finally-block has brought it to 0.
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
    # Regression: an unhandled exception in a handler must be recorded
    # as a 500 in http_requests_total / the duration histogram, the
    # in-flight gauge must return to 0, and the client still gets a
    # 500 (not a NameError masking the real failure).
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
    # Batch summary fields: count matches the items scored and the
    # total covers at least the sum of per-item inference time.
    r = client.post(
        "/predict/batch",
        json={"texts": ["Great quality", "Worst purchase ever", "Works like a charm"]},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == 3 == len(body["results"])
    # label_counts is the tally of the per-item labels, so a caller
    # can read the batch's label mix without walking results.
    tallied: dict[str, int] = {}
    for item in body["results"]:
        tallied[item["label"]] = tallied.get(item["label"], 0) + 1
    assert body["label_counts"] == tallied
    assert sum(body["label_counts"].values()) == body["count"]
    assert body["total_latency_ms"] >= 0
    assert body["total_latency_ms"] + 1.0 >= sum(
        item["latency_ms"] for item in body["results"]
    )
