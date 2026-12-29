"""Convert a merged Hugging Face checkpoint to Q4_K_M with llama.cpp."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from paths import MERGED_DIR


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--llama-dir", type=Path, default=os.getenv("LLAMA_CPP_DIR", "llama.cpp")
    )
    parser.add_argument("--model", type=Path, default=MERGED_DIR)
    parser.add_argument("--output", type=Path, default=Path("model-q4_k_m.gguf"))
    parser.add_argument(
        "--test", action="store_true", help="Run one local llama-cpp-python completion"
    )
    args = parser.parse_args()
    converter = args.llama_dir / "convert_hf_to_gguf.py"
    candidates = [
        args.llama_dir / "build/bin" / name for name in ("llama-quantize", "quantize")
    ]
    binary = next(
        (p for p in candidates if p.is_file() and os.access(p, os.X_OK)),
        shutil.which("llama-quantize"),
    )
    if (
        not binary
        or not converter.is_file()
        or not (args.model / "config.json").is_file()
    ):
        parser.error("Check the merged checkpoint and llama.cpp build paths")
    if args.output.exists():
        parser.error("Output already exists. Choose a new path")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        fp16 = Path(tmp) / "model-f16.gguf"
        result = Path(tmp) / "model-q4.gguf"
        subprocess.run(
            [
                sys.executable,
                converter,
                args.model,
                "--outfile",
                fp16,
                "--outtype",
                "f16",
            ],
            check=True,
        )
        subprocess.run([binary, fp16, result, "Q4_K_M"], check=True)
        result.rename(args.output)
    if args.test:
        from llama_cpp import Llama

        model = Llama(model_path=str(args.output), n_ctx=4096, n_gpu_layers=-1)
        print(
            model.create_completion(prompt="안녕하세요", max_tokens=48, temperature=0)[
                "choices"
            ][0]["text"]
        )


if __name__ == "__main__":
    main()
