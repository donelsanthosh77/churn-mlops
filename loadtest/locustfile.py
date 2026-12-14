"""Load test: CRM users scoring small batches of customers.

uvx locust -f loadtest/locustfile.py --host http://localhost:8000 \
    --headless --users 30 --spawn-rate 10 --run-time 1m --only-summary
"""

import random

from locust import HttpUser, between, task

CONTRACTS = ["month-to-month", "one-year", "two-year"]
PAYMENTS = ["card", "bank-transfer", "electronic-check"]
INTERNET = ["fiber", "dsl", "none"]


def random_customer() -> dict:
    tenure = random.randint(0, 72)
    monthly = round(random.uniform(20, 120), 2)
    return {
        "tenure_months": tenure,
        "monthly_charges": monthly,
        "total_charges": round(tenure * monthly, 2) if tenure > 0 else None,
        "contract": random.choice(CONTRACTS),
        "payment_method": random.choice(PAYMENTS),
        "internet_service": random.choice(INTERNET),
        "support_calls": random.randint(0, 8),
        "is_senior": random.randint(0, 1),
    }


class CrmUser(HttpUser):
    wait_time = between(0.1, 0.5)  # think time between two requests of one user

    @task(10)
    def predict(self) -> None:
        batch = [random_customer() for _ in range(random.randint(1, 20))]
        self.client.post("/predict", json={"customers": batch})

    @task(1)
    def health(self) -> None:
        self.client.get("/health")
