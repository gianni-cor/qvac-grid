"""Summarize CUPTI activity in measured request windows, excluding model loading."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
import subprocess


def summarize(directory, start, end):
    if start >= end:
        raise ValueError("invalid request window")
    counts = defaultdict(lambda: [0, 0])
    for path in directory.glob("*.tsv"):
        with path.open() as trace:
            for line in trace:
                if line.startswith("DROPPED"):
                    raise ValueError(f"{path}: incomplete CUPTI trace")
                begin, finish, device, graph, name = line.rstrip().split("\t")
                if start <= int(begin) < end:
                    if int(finish) < int(begin):
                        raise ValueError(f"{path}: incomplete kernel timing")
                    row = counts[(device, "graph" if int(graph) else "eager", name)]
                    row[0] += 1
                    row[1] += int(finish) - int(begin)
    if not counts:
        raise ValueError(f"{directory}: no launches in request window")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("start_ns", type=int)
    parser.add_argument("end_ns", type=int)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    counts = summarize(args.directory, args.start_ns, args.end_ns)
    names = sorted({key[-1] for key in counts})
    decoded = subprocess.run(["c++filt"], input="\n".join(names) + "\n",
                             text=True, capture_output=True, check=True).stdout.splitlines()
    labels = dict(zip(names, decoded, strict=True))
    with args.output.open("w") as out:
        writer = csv.writer(out)
        writer.writerow(["device", "mode", "launches", "sum_duration_ns", "kernel", "symbol"])
        for (device, mode, name), (calls, duration) in sorted(counts.items(), key=lambda p: -p[1][1]):
            writer.writerow([device, mode, calls, duration, labels[name], name])


if __name__ == "__main__":
    main()
