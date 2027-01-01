#!/usr/bin/env python3
"""Compare greedy tokens and logprobs with auto-sized and explicit recurrent pools.

Run each prompt alone to keep the CUDA graph size identical across launches.
Both servers must start and serve the prompts using native kernels.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import urllib.request

PROMPTS = [[(7919 * (i + 1) * (j + 3)) % 150000 + 1000 for j in range(40 + 37 * i)]
           for i in range(3)]


def serve(command: list[str], port: int,
          env: dict | None = None) -> tuple[list[dict] | None, list[str]]:
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, env=env)
    log: list[str] = []
    try:
        for line in process.stdout:
            log.append(line.rstrip())
            if "listening on" in line:
                break
        else:
            process.wait()
            return None, log
        answers = []
        for prompt in PROMPTS:
            request = urllib.request.Request(
                f"http://127.0.0.1:{port}/generate", method="POST",
                headers={"Content-Type": "application/json"},
                data=json.dumps({"input_ids": prompt, "return_logprob": True,
                                 "top_logprobs_num": 2,
                                 "sampling_params": {"temperature": 0,
                                                     "max_new_tokens": 48}}).encode())
            answers.append(json.loads(urllib.request.urlopen(request, timeout=1800).read()))
        return [{"ids": a.get("output_ids"), "logprobs": a["meta_info"]["output_token_logprobs"],
                 "top": a["meta_info"]["output_top_logprobs"]} for a in answers], log
    finally:
        process.send_signal(signal.SIGTERM)
        try:
            rest, _ = process.communicate(timeout=60)
            log += (rest or "").splitlines()
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def main() -> int:
    server, model, artifacts = sys.argv[1:4]
    port = int(sys.argv[4]) if len(sys.argv) > 4 else 30188
    base = [server, "--model", model, "--artifacts", artifacts, "--port", str(port),
            "--skip-server-warmup", "--disable-model-defaults", "--attention-backend", "fa3",
            "--linear-attn-prefill-backend", "flashinfer"]
    failures, runs = [], []
    second_pool = None
    for run in range(2):
        extra = [] if run == 0 else ["--max-mamba-cache-size", str(second_pool)]
        env = dict(os.environ, CUDA_DISABLE_PTX_JIT="1")
        answers, log = serve(base + extra, port, env)
        text = "\n".join(log)
        if answers is None:
            print(text[-2000:])
            print(f"FAIL server did not start with {extra}")
            return 1
        if "runtime compile:" in text or "compile sidecar" in text:
            failures.append("unexpected runtime compilation")
        pool = next((line for line in log if "max_mamba_cache_size=" in line), "")
        if run == 0:
            match = re.search(r"max_mamba_cache_size=(\d+)", pool)
            if not match:
                print(text[-2000:])
                print("FAIL the auto-sized pool was not reported")
                return 1
            auto_pool = int(match.group(1))
            second_pool = auto_pool - 5 if auto_pool > 5 else auto_pool + 5
        elif f"max_mamba_cache_size={second_pool}" not in pool:
            failures.append(f"--max-mamba-cache-size {second_pool} was not applied")
        runs.append(answers)
    for row, (want, got) in enumerate(zip(*runs)):
        for field in ("ids", "logprobs", "top"):
            if want[field] != got[field]:
                failures.append(f"row {row}: {field} differ between the two pools")
    for failure in failures:
        print("FAIL", failure)
    if failures:
        return 1
    print("greedy outputs and logprobs identical across pool sizes")
    print("component=qwen3_5_native_pool_parity\nstatus=pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
