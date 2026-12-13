"""Small paired interference probes against Chitu's streaming chat endpoint."""

import argparse
import asyncio
import json
from pathlib import Path
import time

import aiohttp


def percentile(values, p):
    if not values:
        return None
    ordered = sorted(values)
    return ordered[round((len(ordered) - 1) * p)]


async def run(args):
    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results = []
    timeout = aiohttp.ClientTimeout(total=args.timeout)
    async with aiohttp.ClientSession(
        timeout=timeout, connector=aiohttp.TCPConnector(limit=0)
    ) as session:

        async def post(path, payload):
            async with session.post(args.url.rstrip("/") + path, json=payload) as r:
                r.raise_for_status()
                return await r.json()

        # Tokenize before timing. Chat-template tokens are additional and are
        # reported by the server's usage object when available.
        encoded = await post(
            "/tokenize",
            {
                "model": args.model,
                "prompt": "Explain the following notes. "
                + "hello world " * args.long_tokens,
                "add_special_tokens": False,
            },
        )
        tokens = encoded["tokens"]
        if len(tokens) < args.long_tokens:
            raise RuntimeError("Prompt source did not yield enough tokens")
        prompts = {}
        for length in (128, args.long_tokens):
            decoded = await post(
                "/detokenize", {"model": args.model, "tokens": tokens[:length]}
            )
            prompts[length] = decoded.get("prompt") or decoded["text"]

        async def request(label, length, output, ready=None):
            row = {
                "id": label,
                "start_unix_ns": time.time_ns(),
                "start_monotonic_ns": time.monotonic_ns(),
                "content_event_unix_ns": [],
                "content_event_monotonic_ns": [],
                "target_prompt_tokens": length,
                "requested_output_tokens": output,
                "error": None,
            }
            payload = {
                "model": args.model,
                "messages": [{"role": "user", "content": prompts[length]}],
                "stream": True,
                # Hold the initial batch until all cohort members are queued.
                "min_batch_size": args.cohort if ready is not None else 1,
                "temperature": 0,
                "max_tokens": output,
                "max_completion_tokens": output,
                "ignore_eos": True,
                "stop_with_eos": False,
                "stream_options": {"include_usage": True},
            }
            try:
                async with session.post(
                    args.url.rstrip("/") + "/v1/chat/completions", json=payload
                ) as response:
                    if response.status != 200:
                        raise RuntimeError(
                            f"HTTP {response.status}: {await response.text()}"
                        )
                    async for raw in response.content:
                        line = raw.decode().strip()
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            break
                        event = json.loads(data)
                        if event.get("usage"):
                            row["usage"] = event["usage"]
                        choices = event.get("choices") or []
                        if not choices:
                            continue
                        delta = choices[0].get("delta") or {}
                        if delta.get("content") or delta.get("reasoning_content"):
                            row["content_event_monotonic_ns"].append(
                                time.monotonic_ns()
                            )
                            row["content_event_unix_ns"].append(time.time_ns())
                            if (
                                ready is not None
                                and len(row["content_event_monotonic_ns"]) == 2
                            ):
                                ready.set()
                if not row["content_event_unix_ns"]:
                    raise RuntimeError("No nonempty content events received")
            except Exception as exc:
                row["error"] = repr(exc)
            finally:
                if ready is not None:
                    ready.set()
                row["end_monotonic_ns"] = time.monotonic_ns()
                row["end_unix_ns"] = time.time_ns()
                results.append(row)
            return row

        warmup = await request("warmup", 128, 16)
        if warmup["error"]:
            raise RuntimeError(warmup["error"])
        results.clear()
        ready_events = [asyncio.Event() for _ in range(args.cohort)]
        cohort = [
            asyncio.create_task(request(f"decode-{i}", 128, args.output_tokens, event))
            for i, event in enumerate(ready_events)
        ]
        try:
            await asyncio.wait_for(
                asyncio.gather(*(event.wait() for event in ready_events)), 60
            )
        except asyncio.TimeoutError:
            for task in cohort:
                task.cancel()
            await asyncio.gather(*cohort, return_exceptions=True)
            raise RuntimeError("Cohort failed to start within 60 seconds; check server")
        await asyncio.sleep(args.delay)
        injection_start_unix = time.time_ns()
        injection_start = time.monotonic_ns()
        pending = sum(not task.done() for task in cohort)
        count = {"control": 0, "single": 1, "train": args.count}[args.mode]
        if pending != args.cohort:
            count = 0
        injected = []
        origin = time.monotonic()
        for i in range(count):
            await asyncio.sleep(max(0, origin + i * args.interval - time.monotonic()))
            injected.append(
                asyncio.create_task(request(f"prefill-{i}", args.long_tokens, 1))
            )
        await asyncio.gather(*cohort, *injected)

    decode = [r for r in results if r["id"].startswith("decode-")]
    # Use the actual first send. An open HTTP stream can have finished decoding.
    injected_rows = [r for r in results if r["id"].startswith("prefill-")]
    if injected_rows:
        earliest = min(injected_rows, key=lambda r: r["start_monotonic_ns"])
        injection_start = earliest["start_monotonic_ns"]
        injection_start_unix = earliest["start_unix_ns"]
    active_at_injection = sum(
        len(events) >= 3 and events[1] <= injection_start < events[-1]
        for events in (r["content_event_monotonic_ns"] for r in decode)
    )
    gaps = [
        (b - a) / 1e6
        for row in decode
        for a, b in zip(
            row["content_event_monotonic_ns"], row["content_event_monotonic_ns"][1:]
        )
        if b >= injection_start
    ]
    ttft = [
        (r["content_event_monotonic_ns"][0] - r["start_monotonic_ns"]) / 1e6
        for r in injected_rows
        if r["content_event_monotonic_ns"]
    ]
    complete = all(
        r["error"] is None
        and r.get("usage", {}).get("completion_tokens") == r["requested_output_tokens"]
        for r in results
    )
    duration = (
        max(r["end_monotonic_ns"] for r in results)
        - min(r["start_monotonic_ns"] for r in results)
    ) / 1e9
    summary = {
        "valid_run": complete
        and pending == active_at_injection == args.cohort
        and all(r["usage"].get("prompt_tokens") is not None for r in injected_rows),
        "output_tokens_per_second": (
            sum(r["usage"]["completion_tokens"] for r in results) / duration
            if complete
            else None
        ),
        "active_decode_at_injection": active_at_injection,
        "cohort_size": args.cohort,
        "latency_clock": "monotonic_ns",
        "decode_content_gap_p50_ms": percentile(gaps, 0.5),
        "decode_content_gap_p95_ms": percentile(gaps, 0.95),
        "decode_content_gap_p99_ms": percentile(gaps, 0.99),
        "decode_gaps_over_100_ms": sum(g > 100 for g in gaps),
        "decode_content_gap_max_ms": max(gaps, default=None),
        "injected_ttft_p95_ms": percentile(ttft, 0.95),
        "failed_requests": sum(r["error"] is not None for r in results),
        "note": "Content-event gaps are a streaming ITL proxy, not verified token ITL.",
    }
    output_path.write_text(
        json.dumps(
            {
                "args": vars(args),
                "clock": "monotonic_ns",
                "injection_start_unix_ns": injection_start_unix,
                "injection_start_monotonic_ns": injection_start,
                "summary": summary,
                "requests": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    print(f"Saved {args.out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:21002")
    parser.add_argument("--model", default="Qwen3-0.6B")
    parser.add_argument("--mode", choices=["control", "single", "train"], required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--cohort", type=int, default=8)
    parser.add_argument("--output-tokens", type=int, default=1024)
    parser.add_argument("--long-tokens", type=int, default=2048)
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--interval", type=float, default=0.05)
    parser.add_argument("--delay", type=float, default=0.2)
    parser.add_argument("--timeout", type=float, default=300)
    options = parser.parse_args()
    if min(options.cohort, options.count) < 1 or options.output_tokens < 3:
        parser.error("cohort and count must be positive and output-tokens must be >=3")
    if options.long_tokens < 128 or min(options.interval, options.delay) < 0:
        parser.error(
            "long-tokens must be >=128; interval and delay must be nonnegative"
        )
    asyncio.run(run(options))
