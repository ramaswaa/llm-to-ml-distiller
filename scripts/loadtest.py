#!/usr/bin/env python3
"""Small closed-loop load test for the classify endpoint. Standard library only.

Usage: python scripts/loadtest.py http://localhost:8080 --seconds 30 --concurrency 8 --texts data.csv
"""

import argparse
import csv
import http.client
import json
import random
import statistics
import threading
import time
from urllib.parse import urlparse


def worker(target, texts, deadline, latencies, errors, lock, seed):
    generator = random.Random(seed)
    connection = http.client.HTTPConnection(target.hostname, target.port, timeout=30)
    while time.perf_counter() < deadline:
        body = json.dumps({"text": generator.choice(texts)})
        started = time.perf_counter()
        try:
            connection.request(
                "POST", "/v1/classify", body, {"content-type": "application/json"}
            )
            response = connection.getresponse()
            response.read()
            ok = response.status == 200
        except (OSError, http.client.HTTPException):
            connection.close()
            ok = False
        elapsed = time.perf_counter() - started
        with lock:
            if ok:
                latencies.append(elapsed)
            else:
                errors.append(elapsed)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    parser.add_argument("--seconds", type=int, default=30)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--texts", required=True, help="CSV file with a 'text' column.")
    args = parser.parse_args()
    with open(args.texts, newline="") as handle:
        texts = [row["text"] for row in csv.DictReader(handle)]
    target = urlparse(args.url)
    latencies: list[float] = []
    errors: list[float] = []
    lock = threading.Lock()
    deadline = time.perf_counter() + args.seconds
    threads = [
        threading.Thread(
            target=worker, args=(target, texts, deadline, latencies, errors, lock, seed)
        )
        for seed in range(args.concurrency)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    latencies.sort()
    percentile = lambda p: latencies[min(len(latencies) - 1, int(len(latencies) * p))] * 1000
    print(
        json.dumps(
            {
                "seconds": args.seconds,
                "concurrency": args.concurrency,
                "requests": len(latencies),
                "errors": len(errors),
                "rps": round(len(latencies) / args.seconds, 1),
                "mean_ms": round(statistics.fmean(latencies) * 1000, 1) if latencies else None,
                "p50_ms": round(percentile(0.50), 1) if latencies else None,
                "p95_ms": round(percentile(0.95), 1) if latencies else None,
                "p99_ms": round(percentile(0.99), 1) if latencies else None,
            }
        )
    )


if __name__ == "__main__":
    main()
