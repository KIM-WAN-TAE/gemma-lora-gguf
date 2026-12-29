# merge_adapter.py (최종 수정본)

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import os

# --- 경로 설정 ---
from paths import MODEL_DIR, ADAPTER_DIR, MERGED_DIR as SAVE_DIR

os.makedirs(SAVE_DIR, exist_ok=True)

# --- 모델 로드 ---
print("[+] 베이스 모델을 CPU로 로딩 중... (시간이 다소 걸릴 수 있습니다)")
# [수정] 모델 전체를 처음부터 CPU에 로드하여 meta tensor 문제를 회피합니다.
base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_DIR,
    torch_dtype=torch.bfloat16,
    device_map="cpu", 
)

print("[+] LoRA 어댑터 적용 중...")
# CPU에 로드된 베이스 모델에 어댑터를 적용합니다.
model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)

# --- 병합 및 저장 ---
print("[+] 모델 병합 중...")
merged_model = model.merge_and_unload() 
# 이제 merged_model은 이미 CPU에 있으므로 추가적인 .to("cpu")가 필요 없습니다.

print(f"[+] 병합된 모델을 '{SAVE_DIR}'에 저장 중...")
merged_model.save_pretrained(SAVE_DIR)

# --- 토크나이저도 함께 저장 ---
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
tokenizer.save_pretrained(SAVE_DIR)

print(f"[✓] 완료! 병합된 모델이 '{SAVE_DIR}'에 저장되었습니다.")
