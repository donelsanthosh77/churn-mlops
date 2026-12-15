# Load test of the prediction API

Measured on 2026-12-15 with `loadtest/locustfile.py` (Locust 2.48.0), one minute per run, batches of
1 to 20 customers and 0.1 to 0.5 s between two requests of a user.

Setup: one container of `churn-api:local` serving model version 3, one uvicorn process, no CPU limit.
Locust, Prometheus and Grafana ran on the same laptop (8 logical CPUs, 3.7 GB of memory for WSL).

| Users | `/predict` req/s | Failures | p50 | p95 | p99 | Container CPU (one reading) |
|---|---|---|---|---|---|---|
| 30 | 68.4 | 0 of 4,107 | 43 ms | 350 ms | 630 ms | 100 % |
| 50 | 72.5 | 0 of 4,319 | 220 ms | 580 ms | 870 ms | 107 % |
| 100 | 84.2 | 0 of 5,017 | 720 ms | 1,100 ms | 1,400 ms | 99 % |

## Reading

- **Saturation: between 30 and 50 users, at about 70 to 85 requests per second.** From 30 to 100
  users the load is 3.3 times higher, the rate grows by only 23 %, and the median latency is 17 times
  higher. The process already uses about one full CPU core at 30 users.
- **No request failed.** Past saturation, requests wait; they are not lost.
- Keep one container below 30 users of this kind. Beyond that, add replicas (`k8s/hpa.yaml`).

## Limits

- One run per level on a laptop, with the load generator on the same machine: expect these numbers to
  change from run to run and to be better on a dedicated server.
- The Kubernetes pods have a limit of 1 CPU, close to what one process used here, but this test did not
  run on Kubernetes.

## Run it again

```
make docker-build
make docker-run        # in another terminal
uvx locust -f loadtest/locustfile.py --host http://localhost:8000 \
    --headless --users 30 --spawn-rate 10 --run-time 1m --only-summary
```
