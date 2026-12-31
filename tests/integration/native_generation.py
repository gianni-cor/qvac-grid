#!/usr/bin/env python3
"""Exercise native sampling and compare greedy token IDs across attention ranks."""
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import re
from threading import Barrier
import urllib.request


def main():
    url = os.environ.get("QVAC_GRID_TEST_NATIVE_HTTP_URL", "").rstrip("/")
    corpus = os.environ.get("QVAC_GRID_TEST_NATIVE_DP_CORPUS")
    if not url or (corpus and not Path(corpus).is_file()):
        return 77
    with urllib.request.urlopen(url + "/get_server_info", timeout=15) as response:
        info = json.load(response)
    ranks = info["attn_dp_size"]
    prompt = "Write a short sentence about a blue sky."

    def generate(params=None, **options):
        sampling = {"temperature": 0, "max_new_tokens": 16, **(params or {})}
        payload = dict(sampling_params=sampling, **options)
        if "input_ids" not in payload:
            payload["text"] = prompt
        req = urllib.request.Request(url + "/generate", json.dumps(payload).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as response:
            result = json.load(response)
        assert result["output_ids"], result
        return result

    if ranks > 1:
        for prompt in ("Write a short sentence about a blue sky.",
                       "What is the capital of Italy? Reply with just the capital."):
            reference = None
            for rank in list(range(ranks)) * 2:
                result = generate(routed_dp_rank=rank)
                assert result["meta_info"]["dp_rank"] == rank
                if reference is None:
                    reference = result["output_ids"]
                assert result["output_ids"] == reference, (prompt, rank, result, reference)

    if corpus and ranks > 1:
        # Change both the owner and the row's position among the gathered
        # expert inputs. Compare exact IDs with the same prompt run alone.
        prompts = json.loads(Path(corpus).read_text())
        params = dict(max_new_tokens=64, ignore_eos=True)

        def greedy(ids, rank):
            result = generate(params, input_ids=ids, routed_dp_rank=rank)
            assert result["meta_info"]["dp_rank"] == rank
            assert len(result["output_ids"]) == params["max_new_tokens"]
            return result["output_ids"]

        assert prompts and all(isinstance(row, list) and row for row in prompts)
        for length in (None, 256, 512):
            rows = [prompts[i % len(prompts)] for i in range(2 * ranks)]
            if length:
                rows = [(row * (length // len(row) + 1))[:length] for row in rows]
            reference = [greedy(row, i % ranks) for i, row in enumerate(rows)]
            for count in (ranks, 2 * ranks):
                with ThreadPoolExecutor(max_workers=count) as pool:
                    for offset in range(ranks):
                        barrier = Barrier(count, timeout=30)

                        def wave(i):
                            barrier.wait()
                            return greedy(rows[i], (i + offset) % ranks)

                        for i, actual in enumerate(pool.map(wave, range(count))):
                            assert actual == reference[i], (length, count, offset, i, actual, reference[i])

    for filters in ({}, {"top_p": 0.9}, {"top_k": 20}, {"top_p": 0.9, "top_k": 20}):
        result = generate(dict(temperature=0.8, ignore_eos=True, **filters))
        assert len(result["output_ids"]) == 16, result
        generate()  # Check progress on the model, not just the HTTP listener.

    generate({"repetition_penalty": 1.2})
    if os.environ.get("QVAC_GRID_TEST_NATIVE_INPUT_LOGPROBS") == "1":
        for k in (0, 3):
            meta = generate(return_logprob=True, logprob_start_len=0,
                            top_logprobs_num=k)["meta_info"]
            rows = meta["input_token_logprobs"]
            assert len(rows) == meta["prompt_tokens"] > 1, meta
            assert all(math.isfinite(row[0]) and row[0] <= 0 for row in rows[1:]), meta
            if k:
                assert all(len(row) == k for row in meta["input_top_logprobs"][1:]), meta

    digits = generate({"regex": "[0-9]{3}"})
    assert re.fullmatch("[0-9]{3}", digits["text"]), digits
    schema = {"type": "object", "properties": {"n": {"type": "integer"}},
              "required": ["n"], "additionalProperties": False}
    obj = generate({"max_new_tokens": 64, "json_schema": json.dumps(schema)})
    assert type(json.loads(obj["text"])["n"]) is int, obj
    generate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
