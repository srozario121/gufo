#!/usr/bin/env python3
"""Opt-in d1 text packed-set, replay, isolation and validation checks.

This build of d1 answers text only: requests with box questions, images or
audio must be rejected with HTTP 400.
"""
import argparse
import concurrent.futures
import json
from pathlib import Path
import time
import urllib.error
import urllib.request


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://127.0.0.1:18886")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    rows, errors = [], []

    def call(name, payload, expected=200):
        start = time.perf_counter()
        try:
            with urllib.request.urlopen(urllib.request.Request(a.url + "/v1/systemone", data=json.dumps(payload).encode(),
                    headers={"Content-Type": "application/json"}), timeout=180) as r:
                status, result = r.status, json.load(r)
        except urllib.error.HTTPError as e:
            status, result = e.code, json.load(e)
        rows.append({"name": name, "wall_ms": (time.perf_counter() - start) * 1000, "status": status, "response": result})
        if status != expected:
            errors.append(f"{name}: {status}, expected {expected}")
        return result

    binary = {"type": "noul", "instructions": "Is the customer asking for a refund?"}
    state = "I was charged twice. Please refund one charge."
    request = {"state": state, "questions": {"q" + str(i): binary for i in range(17)}}
    typed = {"state": state, "questions": {
        "refund": binary,
        "team": {"type": "choice", "instructions": "Which team should handle this?",
                 "criteria": {"billing": "Charges and refunds", "shipping": "Delivery", "technical": "App faults"}},
        "urgency": {"type": "score", "instructions": "How urgent is this?", "criteria": ["Can wait", "Today", "Now"]}}}
    try:
        packed = call("default-17", request)
        explicit = call("explicit-16", {**request, "set_size": 16})
        if packed != explicit:
            errors.append("default packing differs from set_size=16")
        first = call("first-16", {**request, "questions": dict(list(request["questions"].items())[:16])})
        last = call("last-1", {**request, "questions": {"q16": binary}})
        if packed["usage"]["input_tokens"] != first["usage"]["input_tokens"] + last["usage"]["input_tokens"]:
            errors.append("17-question tail did not account for two real prompts")
        if packed["answers"] != {**first["answers"], **last["answers"]}:
            errors.append("ragged tail changed its independent group response")
        split = call("unpacked-17", {**request, "set_size": 1})
        if packed["usage"]["input_tokens"] >= split["usage"]["input_tokens"]:
            errors.append("packing did not reduce repeated state work")
        control = call("typed", typed)
        if call("typed-repeat", typed) != control:
            errors.append("typed: packed replay differs")
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            text_future = pool.submit(call, "concurrent-text", request)
            typed_future = pool.submit(call, "concurrent-typed", typed)
            if text_future.result() != packed or typed_future.result() != control:
                errors.append("concurrent packed requests changed a response")
        for size in [0, -1, 1.5, True, 129]:
            call("bad-set-" + str(size), {**request, "set_size": size}, 400)
        image = "data:image/png;base64,AA=="
        for name, payload in [
                ("box", {"state": None, "questions": {"q": {"type": "box", "instructions": "Where is it?"}}}),
                ("boxes", {"state": None, "questions": {"q": {"type": "boxes", "instructions": "Cats", "max": 2}}}),
                ("image", {**typed, "images": [image]}),
                ("audio-file", {**typed, "files": ["data:audio/wav;base64,AA=="]}),
                ("media", {**typed, "media": [{"type": "image", "url": image}]})]:
            call("text-only-" + name, payload, 400)
        call("too-long-pack", {"state": "words " * 7000,
                             "questions": {"q" + str(i): binary for i in range(100)}, "set_size": 128}, 400)
    except Exception as e:
        errors.append(f"{type(e).__name__}: {e}")
    finally:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps({"records": rows, "errors": errors}, indent=2) + "\n")
    for error in errors: print("FAIL", error)
    print("PASS" if not errors else "FAIL", len(rows), "HTTP checks")
    return bool(errors)


if __name__ == "__main__":
    raise SystemExit(main())
