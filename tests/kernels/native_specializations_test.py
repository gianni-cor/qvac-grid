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
from native_specializations import generate as generate_native

PROBE = sys.argv.pop(1)
CXX = sys.argv.pop(1)
SPECS = ROOT / "kernels/specs/sm90"


def generate(root, output):
    generate_native(root, output, CXX)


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
            # Several row intervals may reuse one tile. Check coverage
            # against the profiles, independent of how tiles are shared.
            device = json.loads((SPECS / "native.json").read_text())["devices"][0]
            declared = {}
            for path in device["overrides"]:
                profile = SPECS / path
                humming = json.loads(profile.read_text()).get("humming")
                if humming:
                    declared.update(json.loads((profile.parent / humming["plans"]).read_text()))
            self.assertEqual(offset, sum(len(p["configs"]) for p in declared.values()))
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
            extra = dict(architectures=["Extra"], rms_striped=[dict(width=2048, threads=32)],
                         hc_columns=[dict(width=2048, splits=[4], column_blocks=32, separate_blocks=8)],
                         deep_gemm="deep_gemm_glm.json")
            (out / "models" / "extra.json").write_text(json.dumps(extra))
            generate(out, out)
            self.assertIn("launch.operator()<2048, 32>", (out / "rms.inc").read_text())
            self.assertIn("width == 2048 && splits == 4", (out / "native_shapes.h").read_text())
            merged = json.loads((out / "deep_gemm.json").read_text())
            for rows in merged.values():
                self.assertEqual(len(rows), len(set(map(tuple, rows))))
            self.assertTrue(any(row[1] == "8192" for row in merged["sm90_tf32_hc_prenorm_gemm_impl"]))
            extra["hc_columns"][0]["splits"] = [3]
            (out / "models" / "extra.json").write_text(json.dumps(extra))
            with self.assertRaisesRegex(ValueError, "column split"):
                generate(out, out)
            extra["gdn"] = dict(head_dim=256)
            (out / "models" / "extra.json").write_text(json.dumps(extra))
            with self.assertRaisesRegex(ValueError, "incompatible gdn"):
                generate(out, out)

    def test_independent_registries(self):
        combined = {}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = json.loads((SPECS / "native.json").read_text())
            for name in ("glm", "deepseek", "qwen"):
                out = root / name
                out.mkdir()
                profile = name + ".json"
                for src in SPECS.rglob("*" + profile):
                    dest = out / src.relative_to(SPECS)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy(src, dest)
                (out / "native.json").write_text(json.dumps(spec))
                generate_native(out, out, CXX, profile)
                families = json.loads((out / "deep_gemm.json").read_text())
                for key, rows in families.items():
                    combined.setdefault(key, set()).update(map(tuple, rows))
                if name == "qwen":
                    self.assertEqual(families, {})
                    self.assertEqual(json.loads((out / "plans.json").read_text()), {})
                    continue
                heads = {32, 64} if name == "glm" else {32}
                self.assertEqual({int(r[0]) for r in families["sm90_fp8_mqa_logits"]}, heads)
                self.assertEqual({int(r[1]) for r in families["sm90_fp8_paged_mqa_logits"]}, heads)
                if name == "deepseek":
                    shapes = json.loads((out / "models" / "deep_gemm_deepseek.json").read_text())["fp8_block32"]
                    self.assertEqual({(int(r[2]), int(r[3])) for r in families["sm90_fp8_gemm_1d2d_impl"]},
                                     {(s["n"], s["k"]) for s in shapes})
                    self.assertEqual({int(r[2]) for r in families["transpose_fp32"]},
                                     {s["k"] // 32 for s in shapes})
                    continue
                for plan in json.loads((out / "plans.json").read_text()).values():
                    self.assertFalse(any(c["use_stream_k"] for c in plan["configs"]))
                    used = {interval[3] for interval in plan["bounds"]}
                    self.assertEqual(used, set(range(len(plan["configs"]))))
                self.assertNotIn("sm90_fp8_gemm_1d2d_impl", families)
                self.assertEqual({int(r[0]) for r in families["sched::sm90_paged_mqa_logits_metadata"]},
                                 set(range(32, 1025, 32)) | {2048, 4096, 8192, 16384, 32768, 58112})
            with self.assertRaisesRegex(ValueError, "distinct profiles"):
                generate_native(SPECS, root, CXX, "typo.json")
            generate(SPECS, root)
            actual = json.loads((root / "deep_gemm.json").read_text())
            self.assertEqual({k: set(map(tuple, v)) for k, v in actual.items()}, combined)

    def test_device_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(SPECS, root, dirs_exist_ok=True)
            spec = json.loads((root / "native.json").read_text())
            spec["devices"].append(dict(device_prefix="test", sms=114, plans=[]))
            (root / "native.json").write_text(json.dumps(spec))
            generate(root, root)
            families = json.loads((root / "deep_gemm.json").read_text())
            for name, pos in (("sm90_fp8_gemm_1d2d_impl", 16), ("sm90_fp8_mqa_logits", 8),
                              ("sched::sm90_paged_mqa_logits_metadata", 2)):
                self.assertEqual({int(r[pos]) for r in families[name]}, {114, 132})
            splits = {(int(r[1]), int(r[5])) for r in families["sm90_tf32_hc_prenorm_gemm_impl"]}
            expected = {(16384, max(1, min(64, sms // ((m + 63) // 64))))
                        for sms in (114, 132) for m in range(1, 16385)}
            self.assertEqual(splits, expected | {(20480, 8), (20480, 16)})
            recipe = root / "models" / "deep_gemm_glm.json"
            recipe.write_text(json.dumps(dict(mqa=dict(heads=[48], exact_schedule_rows=64))))
            with self.assertRaisesRegex(ValueError, "MQA head count"):
                generate(root, root)

    def test_device_prefix_intersections(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(SPECS, root, dirs_exist_ok=True)
            path = root / "native.json"
            spec = json.loads(path.read_text())
            base = spec["devices"][0]
            specific = base | dict(device_prefix=base["device_prefix"] + " 80GB")
            for pair in ([specific, base], [base, specific]):
                path.write_text(json.dumps(spec | dict(devices=pair)))
                with self.assertRaisesRegex(ValueError, "overlapping prefixes"):
                    generate(root, root)
            for other in (specific | dict(sms=114),
                          specific | dict(device_prefix="different"), specific | dict(plans=[])):
                path.write_text(json.dumps(spec | dict(devices=[base, other])))
                generate(root, root)

    def test_device_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(SPECS, root, dirs_exist_ok=True)
            spec = json.loads((root / "native.json").read_text())
            # Two GPUs of the same architecture and SM count with different
            # launch settings. Neither inherits a different GPU's Humming plans.
            for name, tokens in [("first", 16), ("second", 32)]:
                directory = root / "devices" / name
                directory.mkdir()
                override = dict(kda=dict(head_dim=128, chunk_tokens=tokens),
                                ordered_bf16=dict(input_width=4096, output_width=288, min_rows=400))
                (directory / "glm.json").write_text(json.dumps(override))
                spec["devices"].append(dict(device_prefix=name, sms=132,
                                            overrides=[f"devices/{name}/glm.json"]))
            (root / "native.json").write_text(json.dumps(spec))
            generate_native(root, root, CXX, "glm.json")
            plans = json.loads((root / "plans.json").read_text())
            self.assertEqual({p["device_prefix"] for p in plans.values()}, {"NVIDIA H100"})
            source = root / "device.cpp"
            source.write_text("""
#include "native_shapes.h"
#include <cassert>
namespace qvac_grid::native_shapes {
int selected = 0;
int current_device_policy() { return selected; }
}
int main() {
  using namespace qvac_grid::native_shapes;
  for (auto gpu : {"first GPU", "second GPU", "other GPU"}) {
    selected = device_policy(gpu, 132);
    const int expected = gpu[0] == 'f' ? 16 : gpu[0] == 's' ? 32 : 64;
    const auto* policy = kda(128, 12);
    assert(policy->chunk_tokens == expected && policy->max_tokens == 4096);
    int tile = 0;
    assert(dispatch_kda_chunk(policy->chunk_tokens, [&]<int N>() { tile = N; }));
    assert(tile == expected);
    assert(!kda(64, 12));
    assert(ordered_bf16(4096, 288)->min_rows == (expected == 64 ? 320 : 400));
    assert(ordered_bf16(4096, 128)->min_rows == 832);
    selected = device_policy(gpu, 114);
    assert(kda(128, 12)->chunk_tokens == 64);
  }
}
""")
            subprocess.run([CXX, "-std=c++20", source, "-o", root / "device"], check=True)
            subprocess.run([root / "device"], check=True)
            spec["devices"][2]["device_prefix"] = "first GPU"
            (root / "native.json").write_text(json.dumps(spec))
            with self.assertRaisesRegex(ValueError, "overlapping prefixes"):
                generate(root, root)

    def test_isolated_model_device_variants(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(SPECS, root, dirs_exist_ok=True)
            spec = json.loads((root / "native.json").read_text())
            glm = json.loads((root / "models/glm.json").read_text())
            extra = dict(architectures=["Other"], kda=glm["kda"],
                         vector_reduce=dict(top_k=5, packed=False, indexed=True),
                         hc_columns=dict(width=8192, splits=[16, 32], column_blocks=32, separate_blocks=8),
                         mhc_prenorm=dict(width=8192, splits=32))
            spec["profiles"].append("extra.json")
            spec["devices"][0]["overrides"].append("devices/h100/extra.json")
            (root / "native.json").write_text(json.dumps(spec))
            (root / "models/extra.json").write_text(json.dumps(extra))
            (root / "devices/h100/glm.json").write_text(json.dumps(dict(
                kda=dict(head_dim=128, graph_max_seqs=96),
                mix4_striped=dict(width=4096, prefetch_rows=80),
                thresholds=dict(marlin_min_k=4096, norm_thread_boundaries=[512, 2048, 4096]))))
            (root / "devices/h100/extra.json").write_text(json.dumps(dict(
                vector_reduce=dict(top_k=5, packed=True),
                hc_columns=dict(width=8192, column_blocks=64),
                mhc_prenorm=dict(width=8192, splits=16))))
            (root / "devices/h100/deepseek.json").write_text(json.dumps(dict(
                hc_tensor=dict(width=5120, decode_rows=20, tf32_splits=[20, 10]),
                rms_striped=dict(width=5120, threads=32))))
            generate(root, root)
            self.assertIn("n <= 80", (root / "mix4.inc").read_text())
            self.assertIn("launch.operator()<5120, 32>", (root / "rms.inc").read_text())
            dg = json.loads((root / "deep_gemm.json").read_text())
            splits = {(int(r[1]), int(r[5])) for r in dg["sm90_tf32_hc_prenorm_gemm_impl"]}
            self.assertTrue({(32768, 32), (32768, 16), (20480, 20), (20480, 10)} <= splits)
            source = root / "probe.cpp"
            source.write_text("""
#include "native_shapes.h"
#include <cassert>
namespace qvac_grid::native_shapes {
int device = 0;
int current_device_policy() { return device; }
}
int main() {
  using namespace qvac_grid::native_shapes;
  assert(!select_model("missing"));
  for (int gpu : {0, device_policy("NVIDIA H100 test", 132)}) {
    device = gpu;
    assert(select_model("Glm5NextForConditionalGeneration"));
    assert(kda(128, 2)->graph_max_seqs == (gpu ? 96 : 128));
    assert(!vector_reduce(6) && !vector_reduce(8)->indexed);
    assert(thresholds().marlin_min_k == (gpu ? 4096 : 2048));
    assert(norm_threads(1024) == (gpu ? 64 : 32));
    assert(select_model("Other"));
    assert(kda(128, 2)->graph_max_seqs == 128);
    assert(!vector_reduce(8) && vector_reduce(5)->packed == bool(gpu));
    assert(dispatch_vector_reduce(5, []<int K>() { assert(K == 5); }));
    assert(mhc_prenorm(8192)->splits == (gpu ? 16 : 32));
    assert(columns(8192, 32, [&]<int H, int S, int B>() { assert(B == (gpu ? 64 : 32)); }));
    assert(!columns(4096, 4, []<int, int, int>() {}));
    assert(select_model("DeepseekV4ForCausalLM"));
    assert(!kda(128, 2) && vector_reduce(6)->indexed);
    assert(projection(20480)->decode_rows == (gpu ? 20 : 32));
  }
}
""")
            subprocess.run([CXX, "-std=c++20", source, "-o", root / "probe"], check=True)
            subprocess.run([root / "probe"], check=True)
            extra["kda"]["graph_max_seqs"] = 48
            (root / "models/extra.json").write_text(json.dumps(extra))
            generate(root, root)
            extra["architectures"] = glm["architectures"]
            (root / "models/extra.json").write_text(json.dumps(extra))
            with self.assertRaisesRegex(ValueError, "duplicate architecture"):
                generate(root, root)

    def test_malformed_and_oversized_templates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(SPECS, root, dirs_exist_ok=True)
            path = root / "models/glm.json"
            glm = json.loads(path.read_text())
            mix = glm["mix4_striped"][0]
            for patch, reason in [
                (dict(kdaa=glm["kda"]), "unknown glm.json fields"),
                (dict(kda=glm["kda"] | dict(graph_max_seq=9)), "unknown kda fields"),
                (dict(mix4_striped=mix | dict(width=24576, prefetch_splits=[4])), "shared memory"),
                (dict(mix4_striped=mix | dict(splits=[4096])), "shared memory"),
                (dict(vector_reduce=dict(top_k=5, packed=1, indexed=True)), "must be boolean"),
            ]:
                with self.subTest(patch=patch):
                    path.write_text(json.dumps(glm | patch))
                    with self.assertRaisesRegex(ValueError, reason):
                        generate(root, root)
            path.write_text(json.dumps(glm))
            (root / "devices/h100/glm.json").write_text(json.dumps(dict(
                mix4_striped=dict(width=4096, prefetch_splits=[4096]))))
            with self.assertRaisesRegex(ValueError, "shared memory"):
                generate(root, root)

    def test_humming_shared_compilation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(SPECS, root, dirs_exist_ok=True)
            spec = json.loads((root / "native.json").read_text())
            spec["devices"].append(spec["devices"][0] | dict(device_prefix="Other GPU"))
            (root / "native.json").write_text(json.dumps(spec))
            generate(root, root)
            plans = list(json.loads((root / "plans.json").read_text()).values())
            half = len(plans) // 2
            symbols = set()
            for a, b in zip(plans[:half], plans[half:]):
                self.assertEqual(a["symbols"], b["symbols"])
                self.assertNotEqual(a["offset"], b["offset"])
                self.assertEqual(len(a["symbols"]), len(a["configs"]))
                symbols.update(a["symbols"])
            self.assertLess(len(symbols), sum(len(p["configs"]) for p in plans[:half]))
            tuning = json.loads((root / "tuning.json").read_text())
            self.assertTrue(all("symbols" not in p for p in tuning.values()))

    def test_invalid_overrides(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(SPECS, root, dirs_exist_ok=True)
            glm = root / "devices/h100/glm.json"
            row = dict(head_dim=128, chunk_tokens=32)
            for override, reason in [
                (dict(kda=[row, row]), "duplicate device kda"),
                (dict(kda=dict(head_dim=256, chunk_tokens=32)), "unknown kda selector"),
                (dict(kda=dict(head_dim=128, chunk_tokens=48)), "unsupported KDA"),
                (dict(kda=dict(head_dim=128, typo=8)), "unknown kda fields"),
                (dict(gdn=dict(head_dim=128, min_value_heads=32)), "unknown gdn selector"),
                (dict(typo=row), "unsupported device settings"),
                (dict(humming=dict(input_limit=10, plans="../plans.json")), "JSON filename"),
            ]:
                with self.subTest(override=override):
                    glm.write_text(json.dumps(override))
                    with self.assertRaisesRegex(ValueError, reason):
                        generate(root, root)
            # Selecting another model must not open even a malformed GLM file.
            glm.write_text("invalid")
            generate_native(root, root, CXX, "qwen.json")
            spec = json.loads((root / "native.json").read_text())
            for path in ["devices/../glm.json", "/tmp/glm.json", "devices/h100/unknown.json"]:
                spec["devices"][0]["overrides"] = [path]
                (root / "native.json").write_text(json.dumps(spec))
                with self.assertRaisesRegex(ValueError, "invalid or duplicate device override"):
                    generate(root, root)
            (root / "native.json").write_text(json.dumps(spec | dict(target="unsupported")))
            with self.assertRaisesRegex(ValueError, "unsupported native target"):
                generate(root, root)

    def test_ordered_projection_interval(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            shutil.copytree(SPECS, out, dirs_exist_ok=True)
            profile = out / "models" / "glm.json"
            glm = json.loads(profile.read_text())
            router = glm["ordered_bf16"][0]
            del router["min_input_rows"]
            profile.write_text(json.dumps(glm))
            generate(out, out)
            self.assertIn("ordered_bf16_0{2, 320}", (out / "native_shapes.h").read_text())
            router["min_input_rows"] = router["min_rows"]
            profile.write_text(json.dumps(glm))
            with self.assertRaisesRegex(ValueError, "empty ordered BF16 padding interval"):
                generate(out, out)

    def test_multiple_variants(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            shutil.copytree(SPECS, out, dirs_exist_ok=True)
            spec = json.loads((out / "native.json").read_text())
            spec["profiles"].append("extra.json")
            (out / "native.json").write_text(json.dumps(spec))
            glm = json.loads((out / "models" / "glm.json").read_text())
            extra = dict(
                architectures=["Extra"], kda=[glm["kda"], glm["kda"] | dict(head_dim=64),
                     glm["kda"] | dict(heads=12, chunk_tokens=32, max_tokens=8192, graph_max_seqs=96)],
                indexer=dict(heads=16, head_dim=128, tensor_min_columns=256),
                kv_page=dict(head_dim=256, rotary_dim=32, scale_group=32),
                gdn=dict(head_dim=128, key_heads=4, min_value_heads=32, max_prefill_chunk=8192),
                shifted_rms=dict(min_exclusive=1024, max_width=2048),
                pool=glm["pool"] | dict(pool_size=4, ordered_max_columns=524288),
                routing=glm["routing"] | dict(local_experts=48, slots=3072),
            )
            (out / "models" / "extra.json").write_text(json.dumps(extra))
            generate(out, out)
            # Compile the actual generated code, including dispatch for a
            # second layout and exact selectors overriding wildcards.
            source = out / "probe.cpp"
            source.write_text("""
#include "native_shapes.h"
namespace s = qvac_grid::native_shapes;
static_assert(s::kda(128, 12)->chunk_tokens == 32 && s::kda(128, 12)->graph_max_seqs == 96);
static_assert(s::kda(128, 8)->max_tokens == 4096 && s::kda(128, 12)->max_tokens == 8192);
static_assert(s::kda(64, 12) && !s::kda(96, 12));
static_assert(s::gdn(128, 4)->min_value_heads == 32 && s::gdn(128, 8)->min_value_heads == 17);
static_assert(s::ordered_mla(64, 512, 2051)->rows == 8 && !s::ordered_mla(64, 512, 2048));
static_assert(s::pool(4)->ordered_max_columns == 524288 && s::pool(8)->ordered_max_columns == 1048576);
static_assert(s::routing(8, 48)->slots == 3072 && s::routing(8, 36)->slots == 4096);
static_assert(s::indexer(16, 128)->tensor_min_columns == 256 && !s::indexer(16, 64));
static_assert(s::shifted_rms(2048) && !s::shifted_rms(2056) && s::shifted_rms(4096));
int main() {
  int calls = 0;
  s::dispatch_kda(64, [&]<int D>() { calls += D == 64; });
  s::dispatch_kda_chunk(32, [&]<int N>() { calls += N == 32; });
  s::dispatch_indexer(16, 128, [&]<int H, int D>() { calls += H == 16 && D == 128; });
  auto kv = [&]<int D, int R, int S>() { calls += D == 256 && R == 32 && S == 32; };
  s::dispatch_kv_page(256, 32, 32, kv);
  return calls != 4 || s::dispatch_kv_page(256, 64, 32, kv);
}
""")
            subprocess.run([CXX, "-std=c++20", source, "-o", out / "probe"], check=True)
            subprocess.run([out / "probe"], check=True)
            for family, change, reason in (
                ("kda", dict(max_tokens=8192), "duplicate kda"),
                ("kda", dict(chunk_tokens=48), "chunk tile"),
                ("routing", dict(slots=4097), "capacity"),
                ("pool", dict(ordered_max_columns=1048577), "capacity"),
                ("mhc", dict(ffn_rows=33), "mHC policy"),
                ("mhc_prenorm", dict(splits=3), "matching column split"),
            ):
                with self.subTest(family=family, change=change):
                    row = glm[family] | change
                    if reason == "duplicate kda":
                        row = [glm[family], row]
                    (out / "models" / "extra.json").write_text(json.dumps({"architectures": ["Extra"], family: row}))
                    with self.assertRaisesRegex(ValueError, reason):
                        generate(out, out)

    def test_additional_profile_and_duplicate(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            shutil.copytree(SPECS, out, dirs_exist_ok=True)
            spec = json.loads((out / "native.json").read_text())
            profile = spec["devices"][0]
            spec["devices"] = [profile]
            profile["plans"] = ["humming_glm.json"]
            spec["devices"].append(profile | dict(device_prefix="test", sms=42))
            model = json.loads((out / "devices/h100" / "glm.json").read_text())
            model["humming"]["input_limit"] = 7
            (out / "devices/h100" / "glm.json").write_text(json.dumps(model))
            (out / "native.json").write_text(json.dumps(spec))
            generate(out, out)
            tuning = json.loads((out / "tuning.json").read_text())
            self.assertEqual(len(tuning), 2 * len(json.loads((out / "devices/h100/humming_glm.json").read_text())))
            entry = dict(device_name="test GPU", param_dtype="bfloat16", input_activation="silu",
                         input_limit=7, fuse_down=True, use_f16_accum=False, has_bias=False,
                         input_top_k=8, num_experts=36, activation_bits=16, gemm_type="grouped_contiguous",
                         sublayer="w13", quant_method="nvfp4", shape_n=4096, shape_k=4096)
            result = subprocess.run([PROBE, out / "tuning.json"], check=True, text=True,
                                    input="42 " + json.dumps(entry), capture_output=True)
            self.assertTrue(result.stdout.startswith("4096 4096 0 0 16 "))
            for architecture, expected in [("Glm5NextForConditionalGeneration", result.stdout),
                                           ("DeepseekV4ForCausalLM", "rejected\n")]:
                selected = subprocess.run([PROBE, out / "tuning.json", architecture], check=True,
                                          text=True, input="42 " + json.dumps(entry), capture_output=True)
                self.assertEqual(selected.stdout, expected)
            spec["devices"].append(profile)
            (out / "native.json").write_text(json.dumps(spec))
            with self.assertRaisesRegex(ValueError, "duplicate Humming selector"):
                generate(out, out)


if __name__ == "__main__":
    unittest.main()
