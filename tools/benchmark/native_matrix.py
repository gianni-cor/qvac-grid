"""Measure /generate with fixed token IDs and compare greedy responses across runs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import statistics
import time
import urllib.error
import urllib.request


CELLS = ((64, 1), (1024, 1), (4096, 1), (64, 4), (1024, 4))
GREEDY = dict(temperature=0, max_new_tokens=32)


def validate_tokens(tokens, size):
    if (not isinstance(tokens, list) or len(tokens) != size
            or not all(type(t) is int and t >= 0 for t in tokens)):
        raise ValueError(f"unexpected output IDs: {tokens}")


def prompt(length, row):
    return [(row * 193 + i * 31) % 31000 + 100 for i in range(length)]


def request(url, length, row, params):
    ids = prompt(length, row)
    data = {"input_ids": ids, "sampling_params": dict(ignore_eos=True, **params)}
    call = urllib.request.Request(url + "/generate", json.dumps(data).encode(),
                                  {"Content-Type": "application/json"})
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(call, timeout=300) as response:
            result = json.load(response)
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"HTTP {error.code} for {length}/{row}: {error.read(1024)!r}") from error
    elapsed = time.perf_counter() - start
    tokens = result["output_ids"]
    validate_tokens(tokens, params["max_new_tokens"])
    return {"seconds": elapsed, "output_ids": tokens, **data}


def measure(url, output, repeats, skip_min_p=False):
    output.mkdir(parents=True, exist_ok=False)
    for length, concurrency in CELLS:
        with ThreadPoolExecutor(concurrency) as pool:
            rates = []
            for iteration in range(repeats + 1):
                begin = time.perf_counter()
                futures = [pool.submit(request, url, length, row, GREEDY) for row in range(concurrency)]
                results = [job.result() for job in futures]
                duration = time.perf_counter() - begin
                if iteration:
                    rates.append(concurrency * GREEDY["max_new_tokens"] / duration)
                cell = {"responses": results, "seconds": duration}
                (output / f"{length}-{concurrency}-{iteration}.json").write_text(json.dumps(cell))
            print(length, concurrency, "median output tokens/s", round(statistics.median(rates), 2), flush=True)
    for name, filters in (("joint", {}), ("minimum", {"min_p": 0.1})):
        if skip_min_p and "min_p" in filters:
            continue
        params = dict(temperature=0.8, top_k=10, top_p=0.9, max_new_tokens=32, **filters)
        sample = request(url, 64, 0, params)
        (output / f"{name}.json").write_text(json.dumps(sample))


def compare(reference, output, repeats=3):
    matches = total = 0
    variants = {"reference": {}, "candidate": {}}
    cells = {f"{length}-{concurrency}-{i}.json": (length, concurrency)
             for length, concurrency in CELLS for i in range(repeats + 1)}
    for directory in (reference, output):
        if {f.name for f in directory.glob("*-*-*.json")} != cells.keys():
            raise ValueError(f"incomplete matrix or incorrect repeat count in {directory}")
    for name, (length, concurrency) in cells.items():
        path = reference / name
        expected = json.loads(path.read_text())["responses"]
        actual = json.loads((output / name).read_text())["responses"]
        if len(expected) != concurrency or len(actual) != concurrency:
            raise ValueError(f"wrong response count at {name}")
        for index, (ref, obs) in enumerate(zip(expected, actual, strict=True)):
            for side, response in (("reference", ref), ("candidate", obs)):
                validate_tokens(response["output_ids"], GREEDY["max_new_tokens"])
                if (response["input_ids"] != prompt(length, index)
                        or response["sampling_params"] != dict(ignore_eos=True, **GREEDY)):
                    raise ValueError(f"unexpected request at {name} row {index}")
                key = (length, concurrency, index)
                variants[side].setdefault(key, set()).add(tuple(response["output_ids"]))
            total += 1
            if ref["output_ids"] == obs["output_ids"]:
                matches += 1
            else:
                first = next(i for i, (a, b) in enumerate(zip(ref["output_ids"], obs["output_ids"])) if a != b)
                print(f"greedy mismatch {name} row {index} at token {first + 1}")
    for side, rows in variants.items():
        for (length, concurrency, index), outputs in rows.items():
            if len(outputs) > 1:
                print(f"{side} varied across repeats at {length}/{concurrency} row {index}: "
                      f"{len(outputs)} distinct greedy sequences")
    print(f"{matches}/{total} greedy sequences matched")
    return matches == total


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--url")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--skip-min-p", action="store_true", help="omit the min-p probe for DSpark")
    args = parser.parse_args()
    if not (args.url or args.reference) or args.repeats <= 0:
        parser.error("supply --url or --reference and a positive repeat count")
    if args.url:
        measure(args.url.rstrip("/"), args.output, args.repeats, args.skip_min_p)
    if args.reference and not compare(args.reference, args.output, args.repeats):
        raise SystemExit(1)
