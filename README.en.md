[한국어](README.md) · **English**　 /　[All projects](https://github.com/KIM-WAN-TAE?tab=repositories)　 /　[CI](https://github.com/KIM-WAN-TAE/gemma-lora-gguf/actions/workflows/checks.yml)

# Gemma 3 12B | Temple guide

## When to use it

This project adapts Gemma 3 12B to answer visitor questions at Bongeunsa Temple and packages the result for local use. LoRA trains a small set of additional weights while the base model stays fixed.

> **Example** · For two question tokens followed by two answer tokens, the labels look like `[-100, -100, 31, 32]`. The model sees the question, but only the two answer tokens count toward the loss.

## How it works

| Source by feature | What the code does |
| --- | --- |
| [Prepare](supervision.py) | Check that the question tokens match the conversation prefix. Drop samples whose answers disappear during truncation. |
| [Adapt](train_lora.py) | Train the adapter on answer tokens. Compare the same question before and after merging the adapter. |
| [Package](convert_gguf.py) | Convert the merged model to GGUF and quantize it to Q4_K_M to reduce weight storage. |

**My contribution** · I made target validation independent of model loading. The checks below cover data preparation. Answer quality requires a separate evaluation.

[Architecture](#system-architecture) · [Quick start](#quick-start)

## System architecture

[한국어](README.md#시스템-아키텍처) · **English**

Gemma reads the entire conversation, but **only answer tokens contribute to the loss**. Training skips examples whose answers were truncated away. Merging the LoRA weights into the base model produces a single file for local inference after conversion.

[![Gemma 3 · Answer-only training and GGUF export](docs/architecture/system.svg)](docs/architecture/system.svg)

<details>
<summary>How each step works</summary>

1. **Identify the answer** · Verify that the prompt tokens match the start of the full conversation. Set their labels to `-100` so the model reads the question but incurs loss only on the answer.
2. **Train the adapter** · Drop examples with no answer tokens left after truncation. Use the remaining conversations to train a small set of LoRA weights attached to Gemma 3 12B.
3. **Check the merge** · Run the base model with the adapter attached or merge both into a standalone checkpoint. Compare answers to the same question before and after merging.
4. **Export for local use** · Convert the merged checkpoint to F16 GGUF and quantize it to Q4_K_M. A local runtime loads that file without a separate adapter.

</details>

<details>
<summary>View detailed flow · Mermaid</summary>

```mermaid
flowchart TB
    A(["Training examples · JSONL · Question and answer"])
    B["Chat template and tokenizer · Encode the question alone and the full exchange"]
    C{"completion_labels · Does the conversation start with the prompt IDs?"}
    D(["ValueError · Missing or mismatched prompt"])
    E{"has_target · Mask prompt with −100 and keep answers"}
    G["Gemma 3 · 12B + LoRA · train_lora.py · learn from answer tokens"]
    H(["Inference with adapter · inference_lora.py"])
    I["merge_adapter.py · Base model + LoRA"]
    J(["Merged inference · inference_merged.py"])
    K(["GGUF export · Convert to F16, then quantize to Q4_K_M"])
    classDef source fill:#f3f7fb,stroke:#96b9de,color:#18324e,stroke-width:2px
    class A source
    classDef operation fill:#e0eaf5,stroke:#709fd2,color:#18324e,stroke-width:2px
    class B,G,I operation
    classDef decision fill:#bdd3ea,stroke:#3c7bbe,color:#162d46,stroke-width:2px
    class C,D,E decision
    classDef result fill:#22466d,stroke:#22466d,color:#ffffff,stroke-width:2px
    class H,J,K result
    A -->|"messages"| B
    B -->|"prompt_ids · full_ids"| C
    C -->|"no"| D
    C -->|"yes"| E
    E -->|"labels"| G
    G -->|"adapter + base"| H
    G -->|"adapter + base"| I
    I -->|"checkpoint"| J
    I -->|"convert_gguf.py"| K
```

</details>

<details>
<summary>Component interfaces and source files</summary>

| Component | Input | Output and design decision |
| --- | --- | --- |
| [Supervision](supervision.py) | Full IDs and prompt IDs | For `[11,12,31,32]` and `[11,12]`, labels become `[-100,-100,31,32]`. These are illustrative token IDs. |
| [Training](train_lora.py) | Masked examples | Only answer positions contribute to the objective. Truncation can leave no target tokens. |
| [Export](convert_gguf.py) | Merged checkpoint | Create the F16 intermediate before quantization. Compare the same question across adapter, merged and quantized models. |

[`supervision.py`](supervision.py) · [`train_lora.py`](train_lora.py) · [`merge_adapter.py`](merge_adapter.py) · [`convert_gguf.py`](convert_gguf.py)

</details>

## Quick start

<details>
<summary>Get this branch</summary>

```bash
git clone --branch main --single-branch https://github.com/KIM-WAN-TAE/gemma-lora-gguf.git
cd gemma-lora-gguf
```

</details>

**Python 3.12** · From the repository root

```bash
python3 -m unittest discover -s tests -v
python3 convert_gguf.py --help
```

Expect `OK` after 3 tests. The converter then prints its arguments without loading a checkpoint.

### Run the full workflow

Set the paths below and supply an authorized model and JSONL. Run `python3 train_lora.py`, `python3 inference_lora.py`, `python3 merge_adapter.py` and `python3 inference_merged.py` in order. Compare the same prompt before exporting with `python3 convert_gguf.py --llama-dir /path/to/llama.cpp`.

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
