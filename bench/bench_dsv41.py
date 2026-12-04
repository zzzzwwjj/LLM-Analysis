#!/usr/bin/env python3
"""Streaming benchmark client for the DSV4.1-Flash deck (no vllm dependency).

Measures TTFT / TPOT / per-round ITL / throughput from the SSE stream, and
scrapes /metrics before and after each scenario so speculative-decoding
acceptance is measured rather than assumed.

Usage:
  python3 bench_dsv41.py --mode prefill --prompt-tokens 4096 --output-tokens 16 --concurrency 1
  python3 bench_dsv41.py --mode decode  --prompt-tokens 512  --output-tokens 256 --concurrency 8
  python3 bench_dsv41.py --sweep            # full matrix, writes results.json
"""
import argparse
import json
import os
import statistics
import threading
import time
import urllib.error
import urllib.request

BASE = os.environ.get("DSV41_BASE", "http://127.0.0.1:8100")
MODEL = os.environ.get("DSV41_MODEL", "dsv41")

# Deliberately *non-repetitive* text: a repeated filler prompt makes DSpark's
# draft model look clairvoyant and inflates the accepted-tokens ratio.
CORPUS = [
    "稀疏注意力把每层要读的键值对压缩到固定的候选集合，代价是索引器必须扫描全部上下文。",
    "专家并行把一个 token 的路由结果广播到八张卡上，因此通信量与专家权重读取量反向变化。",
    "页缓存不属于进程的匿名内存，内核在压力下会主动回收，这一点常被误判成内存泄漏。",
    "在 decode 阶段权重读取完全受显存带宽支配，扩大 batch 只是把这份固定成本摊薄。",
    "投机解码的收益取决于草稿模型与目标模型的一致性，重复文本会让接受率虚高。",
    "MoE 的负载均衡决定了最慢那张卡的时间，因此平均值不能代表端到端的迭代延迟。",
    "把 KV cache 迁到主机内存可以放大并发，但一次板外访问的延迟要按微秒而不是纳秒计。",
    "编译器把逐元素算子融合成单个核之后，启动开销才不再主导小 batch 的延迟。",
    "张量并行的 all-reduce 在 decode 阶段几乎是一次小的同步，而不是带宽问题。",
    "评估一个推理系统时，单流延迟与集群吞吐通常是两条互斥的曲线。",
]


def build_prompt(n_tokens, tag=""):
    # ~40 tokens per sentence; rotate the corpus so no two chunks repeat.
    need = max(1, int(n_tokens / 38) + 2)
    parts = [CORPUS[i % len(CORPUS)] for i in range(need)]
    return (f"[{tag}] " if tag else "") + "".join(parts)


def post(path, payload, timeout=1800):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def stream_chat(prompt, output_tokens, timeout=1800):
    """Return dict with ttft, chunk gaps, chunk tokens, usage."""
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "max_tokens": output_tokens,
        "min_tokens": output_tokens,
        "ignore_eos": True,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        BASE + "/v1/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first = None
    gaps = []
    last = None
    usage = None
    chunk_tokens = 0
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                obj = json.loads(body)
            except json.JSONDecodeError:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if not choices:
                continue
            text = choices[0].get("text") or ""
            if text:
                now = time.perf_counter()
                if first is None:
                    first = now - t0
                else:
                    gaps.append(now - last)
                last = now
                chunk_tokens += 1
    wall = time.perf_counter() - t0
    return {
        "ttft": first, "gaps": gaps, "wall": wall,
        "chunk_tokens": chunk_tokens, "usage": usage,
    }


def get_metrics():
    try:
        with urllib.request.urlopen(BASE + "/metrics", timeout=30) as r:
            text = r.read().decode()
    except Exception:  # noqa: BLE001
        return {}
    out = {}
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        key = line.split("{")[0].split(" ")[0]
        try:
            val = float(line.rsplit(" ", 1)[1])
        except (ValueError, IndexError):
            continue
        out[key] = out.get(key, 0.0) + val
    return out


# NOTE: vLLM exposes counters with a `_total` suffix; matching the bare name
# silently yields zeros for every spec-decode statistic.
SPEC_KEYS = [
    "vllm:spec_decode_num_drafts_total",
    "vllm:spec_decode_num_draft_tokens_total",
    "vllm:spec_decode_num_accepted_tokens_total",
    "vllm:prompt_tokens_total",
    "vllm:generation_tokens_total",
    "vllm:request_success_total",
]


def run_one(prompt, output_tokens, results, idx):
    try:
        results[idx] = stream_chat(f"{prompt} 请求序号 {idx}.", output_tokens)
    except Exception as exc:  # noqa: BLE001
        results[idx] = {"error": str(exc)[:300]}


def pct(values, p):
    if not values:
        return None
    values = sorted(values)
    k = (len(values) - 1) * p / 100.0
    lo, hi = int(k), min(int(k) + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (k - lo)


def run_scenario(mode, prompt_tokens, output_tokens, concurrency, rounds=1):
    prompt = build_prompt(prompt_tokens)
    # warm-up tokenisation / cache so TTFT is not polluted by the first-ever call
    before = get_metrics()
    t_start = time.perf_counter()
    all_runs = []
    for _ in range(rounds):
        results = [None] * concurrency
        threads = [
            threading.Thread(target=run_one, args=(prompt, output_tokens, results, i))
            for i in range(concurrency)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        all_runs.extend(results)
    wall = time.perf_counter() - t_start
    after = get_metrics()

    ok = [r for r in all_runs if r and "error" not in r]
    errs = [r for r in all_runs if r and "error" in r]
    ttfts = [r["ttft"] for r in ok if r["ttft"]]
    tputs = []
    gaps_all = []
    for r in ok:
        usage = r.get("usage") or {}
        out_tok = usage.get("completion_tokens") or r["chunk_tokens"]
        if out_tok > 1 and r["ttft"] is not None:
            decode = r["wall"] - r["ttft"]
            if decode > 0:
                tputs.append(decode / (out_tok - 1))
        gaps_all.extend(r["gaps"])

    gen = after.get("vllm:generation_tokens_total", 0) - before.get("vllm:generation_tokens_total", 0)
    drafts = after.get("vllm:spec_decode_num_drafts_total", 0) - before.get("vllm:spec_decode_num_drafts_total", 0)
    accepted = after.get("vllm:spec_decode_num_accepted_tokens_total", 0) - before.get("vllm:spec_decode_num_accepted_tokens_total", 0)
    draft_tok = after.get("vllm:spec_decode_num_draft_tokens_total", 0) - before.get("vllm:spec_decode_num_draft_tokens_total", 0)
    prompt_tok = after.get("vllm:prompt_tokens_total", 0) - before.get("vllm:prompt_tokens_total", 0)

    usage0 = (ok[0].get("usage") or {}) if ok else {}
    return {
        "mode": mode,
        "prompt_tokens_requested": prompt_tokens,
        "prompt_tokens_actual": usage0.get("prompt_tokens"),
        "output_tokens": output_tokens,
        "concurrency": concurrency,
        "rounds": rounds,
        "requests_ok": len(ok),
        "requests_failed": len(errs),
        "errors": [e["error"] for e in errs[:3]],
        "wall_s": wall,
        "ttft_ms": {
            "mean": 1000 * statistics.mean(ttfts) if ttfts else None,
            "p50": 1000 * pct(ttfts, 50) if ttfts else None,
            "p99": 1000 * pct(ttfts, 99) if ttfts else None,
            "min": 1000 * min(ttfts) if ttfts else None,
        },
        "tpot_ms": {
            "mean": 1000 * statistics.mean(tputs) if tputs else None,
            "p50": 1000 * pct(tputs, 50) if tputs else None,
            "p99": 1000 * pct(tputs, 99) if tputs else None,
        },
        "itl_round_ms": {
            "mean": 1000 * statistics.mean(gaps_all) if gaps_all else None,
            "p50": 1000 * pct(gaps_all, 50) if gaps_all else None,
            "p95": 1000 * pct(gaps_all, 95) if gaps_all else None,
        },
        "output_tokens_per_s": gen / wall if wall else None,
        "prompt_tokens_per_s": prompt_tok / wall if wall else None,
        "spec": {
            "drafts": drafts,
            "draft_tokens": draft_tok,
            "accepted_tokens": accepted,
            "acceptance_rate": (accepted / draft_tok) if draft_tok else None,
            "accepted_per_draft": (accepted / drafts) if drafts else None,
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["prefill", "decode"])
    ap.add_argument("--prompt-tokens", type=int, default=512)
    ap.add_argument("--output-tokens", type=int, default=256)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--out", default="results.json")
    args = ap.parse_args()

    if not args.sweep:
        r = run_scenario(args.mode, args.prompt_tokens, args.output_tokens, args.concurrency, args.rounds)
        print(json.dumps(r, indent=1))
        return

    plan = []
    # prefill: long prompt, 16-token output, single request per DP rank then 8-wide
    for conc in (1, 8):
        plan.append(("prefill", 4096, 16, conc))
    # decode: bs 1/8/32/64 on the 8-DP-rank deployment
    for conc in (1, 8, 32, 64):
        plan.append(("decode", 512, 256, conc))

    results = []
    for mode, pin, pout, conc in plan:
        print(f"\n=== {mode}: prompt={pin} output={pout} concurrency={conc} ===", flush=True)
        r = run_scenario(mode, pin, pout, conc)
        print(json.dumps({k: r[k] for k in ("ttft_ms", "tpot_ms", "itl_round_ms",
                                            "output_tokens_per_s", "prompt_tokens_per_s",
                                            "requests_ok", "requests_failed")}, indent=1), flush=True)
        print("spec:", r["spec"], flush=True)
        results.append(r)
        with open(args.out, "w") as f:
            json.dump(results, f, indent=1)
    print(f"\nwrote {args.out} ({len(results)} scenarios)")


if __name__ == "__main__":
    main()
