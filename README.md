# ai-fastapi-docker-k8s

A small sentiment-analysis API built with FastAPI, packaged in Docker, with
Kubernetes manifests to run it. I built this as the first project in a series
where I'm learning the infrastructure side of ML services, so the model itself
is deliberately boring — what I actually wanted to practice was everything
around it: health probes, metrics, resource limits, autoscaling, and running
the container as a non-root user.

The model is TF-IDF + logistic regression from scikit-learn, trained at
startup on 36 short example sentences hardcoded in `app/model.py`. It labels
text as `positive` or `negative` with a confidence score. Nobody should use
this classifier for anything real. It exists so the service has something to
serve, and `app/model.py` is the one file you'd swap out for a real model
artifact — the API layer never imports sklearn directly.

## Running it

Locally, without Docker:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Then poke at it:

```bash
curl -s localhost:8000/health
curl -s -X POST localhost:8000/predict -H 'Content-Type: application/json' \
  -d '{"text": "I love this product, it works perfectly"}'
# {"label":"positive","confidence":0.8079,"model_version":"sentiment-tfidf-lr-v1","latency_ms":1.62}
curl -s localhost:8000/metrics | grep http_requests_total
```

The endpoints are `/predict` for one text, `/predict/batch` for up to 100 at
once, and `/predict/explain`, which also returns the tokens that pushed the
score toward the label it picked (`?top_k=` sets how many, 1–20, default 5).
Inputs are capped at 2000 characters and blank text gets a 422. There's also
`/health` (process is up), `/ready` (model loaded), `/version`,
`/model/info`, and `/metrics` in Prometheus format. Every response carries an
`X-Request-ID` header — send your own and it echoes back, as long as it looks
like an id; a very long or punctuation-heavy value gets replaced with a
generated one instead of landing in the logs. Predict responses also include
`X-Model-Version`, which is handy during a rollout when you want to know
which pod answered.

With Docker:

```bash
docker build -t ai-fastapi-docker-k8s:latest .
docker run --rm -p 8000:8000 ai-fastapi-docker-k8s:latest
# or: docker compose up --build
```

The image is `python:3.12-slim`, runs as uid 10001, and has a healthcheck
that hits `/health` every 30 seconds.

On Kubernetes (I used kind commands here; minikube works the same way apart
from the image-load step):

```bash
kind create cluster --name ai-infra
kind load docker-image ai-fastapi-docker-k8s:latest --name ai-infra
kubectl apply -f k8s/
kubectl get pods -l app=ai-inference
kubectl port-forward svc/ai-inference 8080:80
curl -s localhost:8080/health
```

The Deployment runs 2 replicas with requests of 250m CPU / 256Mi memory and
limits of 500m / 512Mi, liveness and readiness probes wired to `/health` and
`/ready`, and a non-root security context. The HPA scales between 2 and 5
replicas at 70% average CPU — note it needs metrics-server in the cluster,
otherwise the HPA just shows `<unknown>` for CPU. If a pod lands in
CrashLoopBackOff, `kubectl logs` will usually tell you the image tag never
made it into the cluster, i.e. the `kind load` step got skipped.

## Tests

```bash
pytest -q
```

42 tests, all passing. They cover the predict endpoints and their edge cases
(blank text, oversized inputs, batch limits, explain's `top_k` bounds), the
metrics output, the request-id header (including malformed ids being
replaced), and a couple of failure paths I cared about — for example, that
an unhandled handler error still shows up as a 500 in the metrics instead of
disappearing.

## Where to look in the code

`app/main.py` is most of it. The interesting part is the middleware: it
assigns the request id, counts requests by route template rather than raw
path (raw paths would let any 404 scan create unbounded Prometheus series),
tracks in-flight requests as a saturation signal, and makes sure handler
exceptions get recorded as 500s before re-raising. The metrics go a bit
beyond request counts — there's a confidence histogram and per-label
prediction counts, which are cheap drift signals: if the label mix or the
average confidence shifts suddenly, the input probably changed.

`app/model.py` is the classifier. `explain()` multiplies TF-IDF values by the
logistic-regression coefficients to rank tokens; that's the whole trick.

`k8s/` has the Deployment, Service, and HPA. Nothing fancy.

## Limits, honestly

The training data is 36 sentences I wrote by hand, so the classifier is a
toy. It retrains on every startup, which is fine at this size and would be
silly with a real dataset — a real version would load a versioned artifact
instead. There's no auth, no rate limiting, and uvicorn runs a single
worker, so don't read production-readiness into the probes and metrics.

One more thing worth stating plainly: I verified the tests and a local run
on my dev VM, but that machine has no Docker or kubectl, so `docker build`
and `kubectl apply` were not actually run there. The manifests are
YAML-validated and the commands above are the standard ones, but if you hit
a snag deploying it, that's why.
