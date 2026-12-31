"""Check the generated SM90 registry and exercise its C++ dispatch on CPU."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/aot"))
from native_specializations import generate

PROBE = sys.argv.pop(1)
SPECS = ROOT / "kernels/specs/sm90"


class NativeSpecializations(unittest.TestCase):
    def test_selectors(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            generate(SPECS, out)
            plans = json.loads((out / "plans.json").read_text())
            self.assertGreaterEqual(len(plans), 18)
            self.assertIn("launch.operator()<1280, 32>", (out / "rms.inc").read_text())
            self.assertIn("mix4<false, 4096, 64, true>", (out / "mix4.inc").read_text())
            cases = (out / "quant.inc").read_text().splitlines()
            self.assertIn("input_kernel<6, 5120, 1024, 256, true, false, 10>", "\n".join(cases))
            requests, expected = [], []
            offset = 0
            for plan in plans.values():
                sms = str(plan["sms"]) + " "
                entry = dict(device_name=plan["device_prefix"] + " test", param_dtype="bfloat16",
                             input_activation="silu", input_limit=plan["input_limit"], fuse_down=True,
                             use_f16_accum=False, has_bias=False, input_top_k=plan["top_k"],
                             num_experts=plan["experts"], activation_bits=plan["bits"],
                             gemm_type="indexed" if plan["indexed"] else "grouped_contiguous",
                             sublayer=plan["sublayer"], quant_method=plan["quant_method"],
                             shape_n=plan["n"] - plan["pad_n"], shape_k=plan["k"] - plan["pad_k"])
                for tile in plan["quant"]:
                    down = plan["sublayer"] == "w2"
                    scatter = plan["top_k"] if not down and not plan["indexed"] else 0
                    args = [scatter, plan["k"], tile["cols"], tile["threads"], tile["separate"], down, plan["input_limit"]]
                    self.assertIn("input_kernel<" + ", ".join(map(json.dumps, args)) + ">",
                                  cases[tile["native_index"]])
                requests.append(sms + json.dumps(entry))
                expected.append([plan["n"], plan["k"], plan["pad_n"], plan["pad_k"],
                                 32 if plan["quant_method"] == "mxfp4" else 16,
                                 *(offset + row[3] for row in plan["bounds"])])
                for mismatch in (dict(device_name="unlisted device"), dict(shape_k=11),
                                 dict(input_limit=-1), dict(input_top_k=99), dict(quant_method="other"), dict(has_bias=True)):
                    requests.append(sms + json.dumps(entry | mismatch))
                    expected.append(None)
                requests.append("0 " + json.dumps(entry))
                expected.append(None)
                offset += len(plan["configs"])
            self.assertGreaterEqual(offset, 390)
            result = subprocess.run([PROBE, out / "tuning.json"], check=True, text=True,
                                    input="\n".join(requests), capture_output=True)
            actual = [None if row == "rejected" else list(map(int, row.split()))
                      for row in result.stdout.splitlines()]
            self.assertEqual(actual, expected)

    def test_model_profiles(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            shutil.copytree(SPECS, out, dirs_exist_ok=True)
            spec = json.loads((out / "native.json").read_text())
            spec["profiles"].append("extra.json")
            (out / "native.json").write_text(json.dumps(spec))
            extra = dict(rms_striped=[dict(width=2048, threads=32)],
                         hc_columns=[dict(width=2048, splits=[4], column_blocks=32, separate_blocks=8)],
                         deep_gemm="deep_gemm_glm.json")
            (out / "extra.json").write_text(json.dumps(extra))
            generate(out, out)
            self.assertIn("launch.operator()<2048, 32>", (out / "rms.inc").read_text())
            self.assertIn("width == 2048 && splits == 4", (out / "native_shapes.h").read_text())
            merged = json.loads((out / "deep_gemm.json").read_text())
            self.assertGreaterEqual(sum(map(len, merged.values())), 80)
            for family, rows in json.loads((out / "deep_gemm_glm.json").read_text()).items():
                for row in rows:
                    self.assertEqual(merged[family].count(row), 1)
            extra["hc_columns"][0]["splits"] = [3]
            (out / "extra.json").write_text(json.dumps(extra))
            with self.assertRaisesRegex(ValueError, "column split"):
                generate(out, out)
            extra["gdn"] = dict(head_dim=256)
            (out / "extra.json").write_text(json.dumps(extra))
            with self.assertRaisesRegex(ValueError, "incompatible gdn"):
                generate(out, out)

    def test_additional_profile_and_duplicate(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            shutil.copytree(SPECS, out, dirs_exist_ok=True)
            spec = json.loads((out / "native.json").read_text())
            profile = spec["humming"][0]
            spec["humming"] = [profile]
            profile["plans"] = ["humming_glm.json"]
            spec["humming"].append(profile | dict(device_prefix="test", sms=42))
            model = json.loads((out / "glm.json").read_text())
            model["humming"]["input_limit"] = 7
            (out / "glm.json").write_text(json.dumps(model))
            (out / "native.json").write_text(json.dumps(spec))
            generate(out, out)
            tuning = json.loads((out / "tuning.json").read_text())
            self.assertEqual(len(tuning), 2 * len(json.loads((out / "humming_glm.json").read_text())))
            entry = dict(device_name="test GPU", param_dtype="bfloat16", input_activation="silu",
                         input_limit=7, fuse_down=True, use_f16_accum=False, has_bias=False,
                         input_top_k=8, num_experts=36, activation_bits=16, gemm_type="grouped_contiguous",
                         sublayer="w13", quant_method="nvfp4", shape_n=4096, shape_k=4096)
            result = subprocess.run([PROBE, out / "tuning.json"], check=True, text=True,
                                    input="42 " + json.dumps(entry), capture_output=True)
            self.assertTrue(result.stdout.startswith("4096 4096 0 0 16 "))
            spec["humming"].append(profile)
            (out / "native.json").write_text(json.dumps(spec))
            with self.assertRaisesRegex(ValueError, "duplicate Humming selector"):
                generate(out, out)


if __name__ == "__main__":
    unittest.main()
