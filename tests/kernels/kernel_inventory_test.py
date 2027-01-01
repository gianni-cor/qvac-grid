"""Check request filtering and reject incomplete CUPTI captures."""
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/benchmark"))
from kernel_inventory import summarize

with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp)
    (path / "1.tsv").write_text("1\t2\t0\t0\tload\n10\t15\t0\t6\top\n16\t19\t0\t7\top\n")
    (path / "2.tsv").write_text("11\t14\t1\t0\top\n20\t23\t1\t0\tafter\n")
    assert summarize(path, 10, 20) == {
        ("0", "graph", "op"): [2, 8], ("1", "eager", "op"): [1, 3]}
    for bad in ("DROPPED\t2\n", "13\t0\t0\t6\top\n"):
        (path / "3.tsv").write_text(bad)
        try:
            summarize(path, 10, 20)
        except ValueError:
            continue
        raise AssertionError("accepted incomplete trace")
