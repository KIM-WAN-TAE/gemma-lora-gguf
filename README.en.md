[한국어](README.md) · **English**　 /　[All projects](https://github.com/KIM-WAN-TAE/KIM-WAN-TAE/blob/main/README.en.md)　 /　[CI](https://github.com/KIM-WAN-TAE/gemma-lora-gguf/actions/workflows/checks.yml)

# Gemma 3 12B | Temple guide

The Bongeunsa guide project used domain conversations about Buddhist terminology and destinations. This repository covers LoRA training and the path from an adapter to a local GGUF model.

## System architecture

The pipeline checks which tokens carry loss before training. Separate adapter and merged inference scripts make it possible to inspect each transition before quantization.

[![Fine-tuning a temple guide](docs/architecture/system.svg)](docs/architecture/system.svg)

<details>
<summary>View the Mermaid diagram</summary>

```mermaid
flowchart TD
A["Prompt and completion in JSONL"] --> B["Chat template and tokenizer"]
B --> C{"Prompt prefix matches?"}
C -->|No| X["Raise alignment error"]
C -->|Yes| D["Mask prompt labels with -100"]
D --> E["Exclude samples with no target"]
E --> F["Gemma 3 12B with LoRA"]
F --> G["Adapter inference"]
F --> H["Merge into base model"]
H --> I["Merged inference"]
H --> J["F16 GGUF to Q4_K_M"]
```

</details>

### Component interfaces

| Component | Input | Output and design decision |
| --- | --- | --- |
| [Supervision](supervision.py) | Full IDs and prompt IDs | For `[11,12,31,32]` and `[11,12]`, labels become `[-100,-100,31,32]`. These are illustrative token IDs. |
| [Training](train_lora.py) | Masked examples | Only answer positions contribute to the objective. Truncation can leave no target tokens. |
| [Export](convert_gguf.py) | Merged checkpoint | Create the F16 intermediate before quantization. Compare the same question across adapter, merged and quantized models. |

## Check whether a target survives truncation

Both rows start with the same prompt. The second has no answer left after truncation, so it is excluded. The IDs are illustrative.

```bash
python3 - <<'PY'
from supervision import completion_labels, has_target
prompt = [11, 12]
for ids in ([11, 12, 31, 32], [11, 12]):
    labels = completion_labels(ids, prompt)
    print(labels, has_target({"labels": labels}))
PY
```

```text
[-100, -100, 31, 32] True
[-100, -100] False
```

## Training and export

| Stage | Design |
| --- | --- |
| [Supervision](supervision.py) | Check that prompt tokens prefix the full conversation. Ignore prompts and padding with `-100`. Filter examples whose answers are truncated away. |
| [Training](train_lora.py) | Format JSONL `prompt` and `completion` fields with the chat template. Seed 42, 90/10 split, 512-token limit and two epochs. |
| [Adapter inference](inference_lora.py) · [Merge](merge_adapter.py) | Check the adapter independently before merging into the base model on CPU. |
| [Export](convert_gguf.py) | Convert to F16 with llama.cpp and quantize to Q4_K_M. Compare with [merged inference](inference_merged.py). |

Override [paths.py](paths.py) with `MODEL_DIR`, `DATA_PATH`, `ADAPTER_DIR` and `MERGED_DIR`. Training requires authorized model access, your JSONL data, CUDA, PyTorch, Transformers, PEFT, Datasets and bitsandbytes. Weights and training conversations are external. No response accuracy or latency benchmark is included.

## Local checks

```bash
python3 -m unittest discover -s tests -v
python3 convert_gguf.py --help
```
