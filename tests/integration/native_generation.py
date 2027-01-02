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
    reference_file = os.environ.get("QVAC_GRID_TEST_NATIVE_GREEDY_REFERENCE")
    if not url or any(p and not Path(p).is_file() for p in (corpus, reference_file)):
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
            if options.get("stream"):
                return [json.loads(line[6:]) for line in response
                        if line.startswith(b"data: ") and b"[DONE]" not in line]
            result = json.load(response)
        if sampling.get("n", 1) > 1:
            assert len(result) == sampling["n"]
            return result
        assert result["output_ids"], result
        return result

    if reference_file:
        # Compare with a separately recorded serial run so a change to both
        # decode and verification cannot silently move the reference.
        cases = json.loads(Path(reference_file).read_text())
        assert cases

        def check_case(case, **options):
            expected = case["output_ids"]
            assert case["input_ids"] and expected
            sampling = dict(max_new_tokens=len(expected), ignore_eos=True)
            sampling.update(case.get("sampling_params", {}))
            result = generate(sampling,
                              input_ids=case["input_ids"], **options)
            actual = result["output_ids"]
            assert actual == expected, (len(case["input_ids"]), options, actual, expected)

        for case in cases:
            check_case(case)
        # Short prefixes can have tied maxima. Compare each greedy row
        # with its own serial output while a neighbor uses a wider top-k
        # or min-p, which take different filter paths during verification.
        if info.get("speculative_algorithm") in (None, "", "DFLASH", "DSPARK"):
            prefixes = list(dict.fromkeys(tuple(c["input_ids"][:7]) for c in cases))[:3]
            greedy_params = dict(ignore_eos=True)
            serial = [generate(greedy_params, input_ids=ids, routed_dp_rank=0)["output_ids"]
                      for ids in prefixes]
            with ThreadPoolExecutor(max_workers=len(prefixes) + 1) as pool:
                for filters in (dict(top_p=0.9, sampling_seed=321), dict(min_p=0.08)):
                    barrier = Barrier(len(prefixes) + 1, timeout=30)

                    def same_batch(index):
                        barrier.wait()
                        if index == len(prefixes):
                            return generate(dict(temperature=0.8, top_k=32, max_new_tokens=32,
                                                 ignore_eos=True, **filters), routed_dp_rank=0)
                        return generate(greedy_params, input_ids=prefixes[index],
                                        routed_dp_rank=0)["output_ids"]

                    results = list(pool.map(same_batch, range(len(prefixes) + 1)))
                    assert results[:-1] == serial, (filters, results[:-1], serial)

        if ranks > 1 and len(cases) > 1:
            # Put short and multi-chunk prompts on separate ranks to exercise
            # local decode while a peer is still processing its prompt.
            ordered = sorted(cases, key=lambda case: len(case["input_ids"]))
            mixed_cases = [ordered[0], *reversed(ordered[1:])][:ranks]
            barrier = Barrier(len(mixed_cases), timeout=30)

            def mixed(rank):
                barrier.wait()
                check_case(mixed_cases[rank], routed_dp_rank=rank)

            with ThreadPoolExecutor(max_workers=len(mixed_cases)) as pool:
                list(pool.map(mixed, range(len(mixed_cases))))

            # Vary admission order on one shard. A short peer must not
            # change where a long prompt is split or its final logits.
            chunk = info.get("chunked_prefill_size") or 0
            if chunk > 0 and len(ordered[-1]["input_ids"]) > chunk:
                peers = [ordered[0], ordered[-1]]
                barrier = Barrier(len(peers), timeout=30)

                def same_shard(case):
                    barrier.wait()
                    check_case(case, routed_dp_rank=0)

                with ThreadPoolExecutor(max_workers=len(peers)) as pool:
                    for _ in range(2):
                        list(pool.map(same_shard, peers))
                        peers.reverse()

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
        # Include single-vector routing, mHC reduction boundaries and
        # recurrent/chunked KDA in the same attention shard.
        for length in (None, 1, 7, 17, 32, 65, 256, 512, "mixed"):
            rows = [prompts[i % len(prompts)] for i in range(2 * ranks)]
            if length:
                sizes = [1] * ranks + [257] * ranks if length == "mixed" else [length] * len(rows)
                rows = [(row * (n // len(row) + 1))[:n] for row, n in zip(rows, sizes)]
            reference = [greedy(row, i % ranks) for i, row in enumerate(rows)]
            if length == 1:
                # A verification block may fit a fused projection alone
                # but exceed its row limit with several local requests.
                with ThreadPoolExecutor(max_workers=ranks) as pool:
                    barrier = Barrier(ranks, timeout=30)

                    def same_rank(i):
                        barrier.wait()
                        return greedy(rows[i], 0)

                    assert list(pool.map(same_rank, range(ranks))) == reference[:ranks]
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
    if info.get("speculative_algorithm") in (None, "", "DFLASH", "DSPARK"):
        for filters in ({}, {"min_p": 0.08, "top_p": 0.9, "top_k": 32}):
            params = dict(temperature=0.95, sampling_seed=321, ignore_eos=True, **filters)
            first = generate(params, routed_dp_rank=0)["output_ids"]
            assert first == generate(params, routed_dp_rank=0)["output_ids"]
        assert len(generate(dict(temperature=0.8, min_p=0.1, ignore_eos=True))["output_ids"]) == 16
        if info.get("speculative_algorithm") == "DSPARK":
            # Share a verification round between a position-keyed draw, an
            # unseeded rejection sample and a greedy prediction.
            params = [dict(temperature=0.85, sampling_seed=321, min_p=0.08),
                      dict(temperature=0.85, min_p=0.1, top_k=32), dict(temperature=0)]
            barrier = Barrier(len(params), timeout=30)

            def draw(i, concurrent=False):
                if concurrent:
                    barrier.wait()
                return generate(dict(params[i], ignore_eos=True, max_new_tokens=48),
                                routed_dp_rank=0)["output_ids"]

            references = {i: draw(i) for i in (0, 2)}
            with ThreadPoolExecutor(max_workers=len(params)) as pool:
                results = list(pool.map(lambda i: draw(i, True), range(len(params))))
            for i, expected in references.items():
                assert results[i] == expected, (i, results[i], expected)
        # Choice zero is the single-request draw. Each later choice can
        # also be replayed as an independent request, including across zero.
        params = dict(temperature=1.0, ignore_eos=True)
        parallel = generate({**params, "n": 3, "sampling_seed": -1}, routed_dp_rank=0)
        for i, choice in enumerate(parallel):
            alone = generate({**params, "sampling_seed": i - 1}, routed_dp_rank=0)
            assert choice["output_ids"] == alone["output_ids"], (i, choice, alone)
        token = generate(return_logprob=True, return_text_in_logprobs=True)
        _, selected, piece = token["meta_info"]["output_token_logprobs"][0]
        if piece and piece.isascii():
            forced = dict(logit_bias={str(selected): 100}, min_new_tokens=4)
            for field, value in (("stop", piece), ("stop_regex", re.escape(piece))):
                result = generate({**forced, field: [value]})
                assert result["output_ids"] == [selected] * 5, result
                assert result["text"] == piece * 4, result
            for field, value in (("stop", piece * 4), ("stop_regex", re.escape(piece * 4))):
                params = {**forced, field: [value]}
                result = generate(params)
                assert result["output_ids"] == [selected] * 8, result
                assert result["text"] == piece * 4, result
                chunks = generate(params, stream=True)
                assert chunks[-1]["text"] == result["text"]
                assert all(result["text"].startswith(c["text"]) for c in chunks), chunks
        ids = [selected, 0, selected]
        meta = generate(return_logprob=True, top_logprobs_num=2,
                        token_ids_logprob=ids)["meta_info"]
        choices = meta["output_token_ids_logprobs"]
        assert len(choices) == len(meta["output_token_logprobs"])
        assert all([v[1] for v in row] == ids for row in choices)
        assert choices[0][0][:2] == meta["output_token_logprobs"][0][:2]
        assert all(len(row) == 2 for row in meta["output_top_logprobs"])
        if info.get("enable_mixed_chunk"):
            lengths = [1, max(2, info["chunked_prefill_size"] + 1)]
            def one(n):
                return generate(dict(ignore_eos=True), input_ids=[selected] * n,
                                routed_dp_rank=0)["output_ids"]
            reference = [one(n) for n in lengths]
            with ThreadPoolExecutor(max_workers=2) as pool:
                assert list(pool.map(one, lengths)) == reference
    if info.get("speculative_algorithm") in ("DFLASH", "DSPARK"):
        token = generate()["output_ids"][0]
        forced = dict(logit_bias={str(token): 100}, stop_token_ids=[token])
        assert generate(forced)["output_ids"] == [token]
        minimum = generate(dict(forced, min_new_tokens=12))["output_ids"]
        assert len(minimum) == 13 and token not in minimum[:12] and minimum[-1] == token, minimum
    if os.environ.get("QVAC_GRID_TEST_NATIVE_INPUT_LOGPROBS") == "1":
        for k in (0, 3):
            meta = generate(return_logprob=True, logprob_start_len=0,
                            token_ids_logprob=[0, 1], top_logprobs_num=k)["meta_info"]
            asked = meta["input_token_ids_logprobs"]
            assert len(asked) == meta["prompt_tokens"] and asked[0] is None
            assert all([v[1] for v in row] == [0, 1] for row in asked[1:])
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
