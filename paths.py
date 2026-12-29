"""One set of local paths for training, inference, merging and export."""

import os

MODEL_DIR = os.environ.get("MODEL_DIR", "models/gemma-3-12b-it")
DATA_PATH = os.environ.get("DATA_PATH", "data/train.jsonl")
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "gemma3_lora_fixed")
ADAPTER_DIR = os.environ.get("ADAPTER_DIR", OUTPUT_DIR)
MERGED_DIR = os.environ.get("MERGED_DIR", "models/merged")
