import os
import random
import time

import requests


def _float_env(name, default):
    value = os.getenv(name)
    if value is None:
        return float(default)
    return float(value)


def _int_env(name, default):
    value = os.getenv(name)
    if value is None:
        return int(default)
    return int(value)


def _payload(rng: random.Random):
    regime = rng.choices(["low", "medium", "high"], weights=[0.45, 0.4, 0.15], k=1)[0]
    if regime == "low":
        mean_invoice = max(5.0, rng.lognormvariate(4.7, 0.5))
        unique_items = max(1.0, rng.gauss(2.5, 1.0))
        recency = max(0.0, rng.gauss(25.0, 12.0))
        value_trend = min(1.0, max(-1.0, rng.gauss(-0.05, 0.2)))
        slope = min(0.3, max(-0.3, rng.gauss(-0.03, 0.07)))
    elif regime == "high":
        mean_invoice = max(50.0, rng.lognormvariate(6.2, 0.6))
        unique_items = max(2.0, rng.gauss(9.0, 3.0))
        recency = max(0.0, rng.gauss(4.0, 4.0))
        value_trend = min(1.0, max(-1.0, rng.gauss(0.15, 0.25)))
        slope = min(0.3, max(-0.3, rng.gauss(0.05, 0.08)))
    else:
        mean_invoice = max(15.0, rng.lognormvariate(5.4, 0.5))
        unique_items = max(1.0, rng.gauss(5.0, 2.0))
        recency = max(0.0, rng.gauss(12.0, 8.0))
        value_trend = min(1.0, max(-1.0, rng.gauss(0.03, 0.2)))
        slope = min(0.3, max(-0.3, rng.gauss(0.0, 0.07)))
    payload = {
        "CustomerID": str(rng.randint(10000, 99999)),
        "mean_invoice_value": float(mean_invoice),
        "value_trend": float(value_trend),
        "invoice_value_slope": float(slope),
        "days_since_last": float(recency),
        "avg_unique_items": float(unique_items),
    }
    if rng.random() < 0.03:
        payload.pop(rng.choice(list(payload.keys() - {"CustomerID"})))
    return payload


def main():
    base_url = os.getenv("API_URL", "http://localhost:5001").rstrip("/")
    rps = _float_env("RPS", 2.0)
    duration_seconds = _int_env("DURATION_SECONDS", 600)
    timeout_seconds = _float_env("TIMEOUT_SECONDS", 2.0)
    seed = _int_env("SEED", 42)
    rng = random.Random(seed)

    end_time = time.time() + duration_seconds
    sleep_s = 1.0 / rps if rps > 0 else 0.5
    ok = 0
    fail = 0

    while time.time() < end_time:
        payload = _payload(rng)
        try:
            resp = requests.post(f"{base_url}/predict", json=payload, timeout=timeout_seconds)
            if resp.status_code == 200:
                ok += 1
            else:
                fail += 1
        except Exception:
            fail += 1
        time.sleep(sleep_s)

    print(f"sent_ok={ok} sent_fail={fail} rps={rps} duration_seconds={duration_seconds}")


if __name__ == "__main__":
    main()


