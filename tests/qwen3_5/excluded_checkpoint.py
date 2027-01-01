"""Both nested and flat exports of the retired dense layout must be rejected."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def run(root, config):
    (root / "config.json").write_text(json.dumps(config))
    return subprocess.run([sys.argv[1], root], text=True, capture_output=True)


with tempfile.TemporaryDirectory() as temp:
    root = Path(temp)
    text = dict(hidden_size=5120, intermediate_size=17408, num_hidden_layers=64,
                num_attention_heads=24, num_key_value_heads=4, linear_num_value_heads=48,
                full_attention_interval=4, vocab_size=248320, head_dim=256, mtp_num_hidden_layers=1)
    for nested in (True, False):
        config = (dict(architectures=["Qwen3_5ForConditionalGeneration"], text_config=text)
                  if nested else dict(architectures=["Qwen3_5ForCausalLM"], **text))
        for quantization in ({}, {"quantization_config": {"quant_method": "modelopt"}}):
            result = run(root, {**config, **quantization})
            if result.returncode == 0 or "Unsupported checkpoint layout: Qwen3.8-27B" not in result.stderr:
                raise RuntimeError(result.stdout + result.stderr)
    result = run(root, dict(architectures=["Qwen3_5ForConditionalGeneration"],
                            text_config={**text, "num_hidden_layers": 32}))
    if result.returncode:
        raise RuntimeError(result.stderr)
