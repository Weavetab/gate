import os
from pathlib import Path

from huggingface_hub import HfApi

MODEL_CARD = """---
license: apache-2.0
language:
  - en
library_name: weavetab-gate
tags:
  - zero-shot-classification
  - onnx
  - int8
  - rust
  - multimodal
  - weavetab
---

# Weavetab Gate v2.0 (`weavetab/gate-2`)

Fine-tuned & quantized INT8 ONNX weights (`<= 90 MB` combined) for **[Weavetab Gate](https://github.com/Weavetab/gate)** — a local-first multimodal zero-shot decision engine in Rust with native Node.js (`@weavetab/gate`), Python (`weavetab-gate`), and C bindings.

- **GitHub**: [Weavetab/gate](https://github.com/Weavetab/gate)
- **npm**: `npm install @weavetab/gate`
- **PyPI**: `pip install weavetab-gate`
- **crates.io**: `cargo add weavetab-gate`
- **Website**: [weavetab.dev](https://weavetab.dev) · [contact@weavetab.dev](mailto:contact@weavetab.dev)

## Attribution & License

Licensed under **Apache-2.0**. See `NOTICE` for full upstream model attribution:
- Unified text zero-shot NLI encoder derived from `MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33` (MIT) and `Qwen/Qwen3-8B` / `MoritzLaurer/deberta-v3-large-zeroshot-v2.0` distillation (Apache-2.0 / MIT)
- Vision encoder derived from `wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M` (MIT)
"""

ROOT = Path(__file__).resolve().parent.parent
OPT = ROOT / "dist_weights" / "opt_v20"


def main() -> None:
    required = [
        OPT / "text" / "model_i8.onnx",
        OPT / "text" / "tokenizer.json",
        OPT / "vision" / "model_i8.onnx",
        OPT / "vision" / "tokenizer.json",
    ]
    for p in required:
        if not p.exists() or p.stat().st_size == 0:
            raise FileNotFoundError(f"missing weight artifact: {p}")

    total_onnx = required[0].stat().st_size + required[2].stat().st_size
    assert total_onnx <= 90_000_000, f"ONNX size budget exceeded: {total_onnx} > 90,000,000"
    print(f"Verified ONNX budget: {total_onnx / 1e6:.2f} MB ({total_onnx:,} bytes <= 90 MB)")

    for doc in ("LICENSE", "NOTICE"):
        src = ROOT / doc
        if src.exists():
            (OPT / doc).write_bytes(src.read_bytes())
    (OPT / "README.md").write_text(MODEL_CARD, encoding="utf-8")

    token = os.environ.get("HF_TOKEN")
    api = HfApi(token=token) if token else HfApi()
    api.create_repo(repo_id="weavetab/gate-2", repo_type="model", exist_ok=True)
    api.upload_folder(
        folder_path=str(OPT),
        repo_id="weavetab/gate-2",
        repo_type="model",
        allow_patterns=["text/model_i8.onnx", "text/tokenizer.json", "vision/model_i8.onnx", "vision/tokenizer.json", "LICENSE", "NOTICE", "README.md"],
    )
    print("Uploaded optimized weights to https://huggingface.co/weavetab/gate-2")


if __name__ == "__main__":
    main()
