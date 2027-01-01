"""Regression tests for the HTTP smoke benchmark and its greedy comparisons."""
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/benchmark"))
import native_matrix as matrix


class NativeMatrix(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_comparison(self):
        def generate(req, timeout):
            count = json.loads(req.data)["sampling_params"]["max_new_tokens"]
            return io.BytesIO(json.dumps({"output_ids": [123] * count}).encode())

        baseline, candidate = self.root / "base", self.root / "new"
        with patch.object(matrix.urllib.request, "urlopen", side_effect=generate):
            matrix.measure("http://mock", baseline, 1)
            matrix.measure("http://mock", candidate, 1, skip_min_p=True)
        self.assertTrue((baseline / "minimum.json").is_file())
        self.assertFalse((candidate / "minimum.json").exists())
        self.assertTrue(matrix.compare(baseline, candidate, 1))
        cell = candidate / "64-4-1.json"
        data = json.loads(cell.read_text())
        data["responses"][2]["output_ids"][-1] += 1
        cell.write_text(json.dumps(data))
        with patch("sys.stdout", new_callable=io.StringIO) as log:
            self.assertFalse(matrix.compare(baseline, candidate, 1))
            self.assertIn("row 2 at token 32", log.getvalue())
            self.assertIn("candidate varied across repeats", log.getvalue())
            self.assertNotIn("reference varied", log.getvalue())
        data["responses"][1]["input_ids"][0] += 1
        cell.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "unexpected request"):
            matrix.compare(baseline, candidate, 1)
        data["responses"].pop()
        cell.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "response count"):
            matrix.compare(baseline, candidate, 1)
        cell.unlink()
        (baseline / cell.name).unlink()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            matrix.compare(baseline, candidate, 1)

    def test_bad_tokens(self):
        for ids in ([], [False], [-1], [1.1], "x"):
            with self.assertRaises(ValueError):
                matrix.validate_tokens(ids, 1)


if __name__ == "__main__":
    unittest.main()
