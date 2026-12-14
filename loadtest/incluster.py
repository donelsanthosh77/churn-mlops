"""Load generator that runs INSIDE the cluster, through the Service (survives pod swaps).

python incluster.py <seconds> <threads>
"""

import json
import random
import sys
import threading
import time
import urllib.request
from collections import Counter

URL = "http://churn-api/predict"
CONTRACTS = ["month-to-month", "one-year", "two-year"]
PAYMENTS = ["card", "bank-transfer", "electronic-check"]
INTERNET = ["fiber", "dsl", "none"]
counts: Counter = Counter()
versions: Counter = Counter()
lock = threading.Lock()


def customer() -> dict:
    tenure = random.randint(1, 72)
    monthly = round(random.uniform(20, 120), 2)
    return {
        "tenure_months": tenure,
        "monthly_charges": monthly,
        "total_charges": round(tenure * monthly, 2),
        "contract": random.choice(CONTRACTS),
        "payment_method": random.choice(PAYMENTS),
        "internet_service": random.choice(INTERNET),
        "support_calls": random.randint(0, 8),
        "is_senior": random.randint(0, 1),
    }


def worker(deadline: float) -> None:
    while time.time() < deadline:
        body = json.dumps({"customers": [customer() for _ in range(20)]}).encode()
        req = urllib.request.Request(URL, body, {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                version = json.load(resp)["model_version"]
            with lock:
                counts["ok"] += 1
                versions[version] += 1
        except Exception:
            with lock:
                counts["failed"] += 1


def main() -> None:
    seconds, threads = int(sys.argv[1]), int(sys.argv[2])
    deadline = time.time() + seconds
    pool = [threading.Thread(target=worker, args=(deadline,)) for _ in range(threads)]
    for t in pool:
        t.start()
    for t in pool:
        t.join()
    print(f"requests={counts['ok'] + counts['failed']} ok={counts['ok']} failed={counts['failed']}")
    for version, n in versions.most_common():
        print(f"  model_version={version}: {n}")


if __name__ == "__main__":
    main()
