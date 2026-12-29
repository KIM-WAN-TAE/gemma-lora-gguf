[한국어](README.md) · **English**　 /　[All projects](https://github.com/KIM-WAN-TAE/KIM-WAN-TAE/blob/main/README.en.md)　 /　[CI](https://github.com/KIM-WAN-TAE/gemma-lora-gguf/actions/workflows/checks.yml)

# Gemma 3 12B | Temple guide

The Bongeunsa guide project used domain conversations about Buddhist terminology and destinations. This repository covers LoRA training and the path from an adapter to a local GGUF model.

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
