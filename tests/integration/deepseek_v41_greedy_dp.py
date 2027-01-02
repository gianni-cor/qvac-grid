#!/usr/bin/env python3
"""Check greedy token IDs on each attention rank of an idle V4.1 server."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from threading import Barrier
import urllib.request


def main():
    url = os.environ.get("QVAC_GRID_TEST_V41_HTTP_URL", "").rstrip("/")
    corpus = os.environ.get("QVAC_GRID_TEST_V41_HTTP_CORPUS")
    if not url or not corpus or not Path(corpus).is_file():
        return 77
    with urllib.request.urlopen(url + "/get_server_info", timeout=30) as response:
        info = json.load(response)
    ranks = info["attn_dp_size"]
    if ranks < 2 or info["ep_size"] != ranks or info["moe_runner_backend"] != "humming_adaptive":
        return 77

    slots = [state["effective_max_running_requests_per_dp"] for state in info["internal_states"]]
    total = info.get("max_running_requests") or 0
    if total >= ranks:
        base, extra = divmod(total, ranks)
        assert slots == [base + (rank < extra) for rank in range(ranks)], (total, slots)

    prompts = json.loads(Path(corpus).read_text())
    sampling = dict(temperature=0, max_new_tokens=32, ignore_eos=True)

    def generate(prompt, rank, params=sampling, on_first_token=None, metadata=None):
        payload = dict(input_ids=prompt, sampling_params=params, routed_dp_rank=rank)
        if on_first_token:
            payload["stream"] = True
        request = urllib.request.Request(
            url + "/generate", data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            if on_first_token:
                result = None
                for line in response:
                    if not line.startswith(b"data: ") or b"[DONE]" in line:
                        continue
                    result = json.loads(line[6:])
                    if on_first_token and result["output_ids"]:
                        on_first_token()
                        on_first_token = None
                assert result is not None
            else:
                result = json.load(response)
        assert result["meta_info"]["dp_rank"] == rank, result["meta_info"]
        if metadata is not None:
            metadata.update(result["meta_info"])
        tokens = result["output_ids"]
        assert len(tokens) == params["max_new_tokens"], result
        return tokens

    def check(prompt, owners):
        reference = None
        for _ in range(2):
            for rank in owners:
                tokens = generate(prompt, rank)
                if reference is None:
                    reference = tokens
                assert tokens == reference, (len(prompt), rank, tokens, reference)

    def repeated(index, length):
        ids = prompts[index % len(prompts)]["input_ids"]
        return (ids * (length // len(ids) + 1))[:length]

    if expected := os.environ.get("QVAC_GRID_TEST_V41_SOLO_DRAFTS"):
        # Check proposal accounting when the solo width differs from the
        # largest graph captured by the worker.
        assert info.get("speculative_adaptive") and int(expected) > 0
        meta = {}
        generate(prompts[0]["input_ids"], 0, metadata=meta)
        assert meta["spec_verify_ct"] > 0
        assert meta["spec_num_proposed_drafts"] == int(expected) * meta["spec_verify_ct"], meta

    chunk = info.get("chunked_prefill_size")
    if not info["disable_radix_cache"] and chunk and chunk > 0:
        params = dict(sampling, max_new_tokens=96)
        for i, length in enumerate((chunk + 1, 2 * chunk, 8 * chunk)):
            if length + params["max_new_tokens"] > info["context_length"]:
                continue
            prompt = repeated(i, length)
            cold = generate(prompt, 0, params)
            meta = {}
            assert generate(prompt, 0, params, metadata=meta) == cold, (length, meta)
            hits = meta["cached_tokens"]
            assert generate(prompt, 1, params) == cold, length
            if length >= 2 * chunk and chunk >= 1024:
                assert hits > 0, (length, hits)
            print(f"Identical greedy tokens for {length} inputs with {hits} cached tokens")

    check(prompts[0]["input_ids"], range(ranks))
    print(f"Identical greedy tokens across {ranks} attention ranks")

    # Start a peer prefill after the first token, while the first shard is
    # decoding. Simultaneous submissions can instead land in one prefill.
    if info["context_length"] >= 1024 + sampling["max_new_tokens"]:
        short, long = repeated(0, 64), repeated(1, 1024)
        expected = [generate(short, 0), generate(long, 1)]
        with ThreadPoolExecutor(max_workers=1) as pool:
            for rank in (0, 1):
                peers = []

                def start_peer():
                    peers.append(pool.submit(generate, long, 1 - rank))

                actual = generate(short, rank, on_first_token=start_peer)
                assert len(peers) == 1
                assert [actual, peers[0].result()] == expected, (rank, actual, expected)
        print("Identical greedy tokens during staggered prefill and decode")

    # Repeated input creates tied scores at the sparse indexer's top-k cutoff.
    # Hold the owner fixed to isolate selection from the expert reduction.
    length = 2048
    if info["context_length"] >= length + sampling["max_new_tokens"]:
        for index in range(min(4, len(prompts))):
            check(repeated(index, length), [0])
        print(f"Identical greedy tokens with {length}-token repeated inputs")
    # Move each prompt through different positions in the gathered expert
    # input. An uneven wave also exercises the return on idle ranks.
    workloads = [(512, ranks), (2048, ranks // 2)]
    # Grow the router operand and cross the small projection kernels'
    # row limit when each request contributes a verification window.
    limit = (info.get("max_running_requests") or 0) // ranks
    sizes = (3, 8) if info.get("speculative_algorithm") == "DSPARK" else (3,)
    for per_rank in sorted({min(limit, n) for n in sizes}):
        if per_rank <= 1:
            continue
        workloads.append((64, ranks * per_rank))
        # One batched HTTP request keeps admission independent of client
        # thread timing. Mix lengths across KV block boundaries so the
        # verification windows in a shard need different split counts.
        for lengths in ((63,), (128,), (1, 64, 65, 257)):
            if info["context_length"] < max(lengths) + sampling["max_new_tokens"]:
                continue
            count = max(len(lengths), min(4, len(prompts)))
            inputs = [repeated(i, lengths[i % len(lengths)]) for i in range(count)]
            reference = [generate(prompt, 0) for prompt in inputs]
            indices = [(i + i // ranks) % len(inputs) for i in range(ranks * per_rank)]
            payload = dict(input_ids=[inputs[i] for i in indices], sampling_params=sampling)
            request = urllib.request.Request(
                url + "/generate", data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(request, timeout=120) as response:
                results = json.load(response)
            assert len(results) == len(indices)
            for i, result in zip(indices, results):
                assert result["output_ids"] == reference[i], (lengths, i, result["output_ids"], reference[i])
            print(f"Identical greedy tokens for {len(indices)} batched inputs of lengths {lengths}")
    # Only a full chunk on every shard exercises two-batch overlap.
    if info.get("enable_two_batch_overlap") and chunk and chunk > 0:
        workloads.append((chunk, ranks))
    for length, count in workloads:
        if info["context_length"] < length + sampling["max_new_tokens"]:
            continue
        barrier = Barrier(count, timeout=30)

        def wave(index):
            prompt = repeated(index, length)
            barrier.wait()
            return generate(prompt, (index + offset) % ranks)

        reference = [generate(repeated(i, length), i % ranks) for i in range(count)]
        with ThreadPoolExecutor(max_workers=count) as pool:
            for offset in (0, 1, ranks - 1):
                tokens = list(pool.map(wave, range(count)))
                for i, (actual, expected) in enumerate(zip(tokens, reference)):
                    assert actual == expected, (length, count, offset, i, actual, expected)
        print(f"Identical greedy tokens after rotating {count} concurrent {length}-token inputs")
    if info.get("speculative_algorithm") == "DSPARK":
        # Exercise the unfiltered temperature softmax and the filtered
        # first-token sampler before speculative acceptance and correction.
        for top_k, top_p in [(-1, 1.0), (20, 0.8)]:
            params = dict(sampling, temperature=0.8, top_k=top_k, top_p=top_p)
            generate(prompts[0]["input_ids"], 0, params)
        print("DSpark generated full sampled responses with and without filtering")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
