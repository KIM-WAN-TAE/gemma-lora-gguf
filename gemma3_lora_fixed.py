# -*- coding: utf-8 -*-
"""
Gemma-3-12B-IT + LoRA 미세조정 스크립트 (수정 통합본)
────────────────────────────────────────────────────────
핵심 수정:
• fast 토크나이저 실패 시 slow로 자동 폴백
• evaluation_strategy 파라미터 이름 교정
• gradient checkpointing 사용 시 model.config.use_cache=False
• 학습 배치 0개가 되던 monkey-patch 완전 제거
• 디버그 로그로 전처리/데이터 크기/스텝 수 확인
"""

from __future__ import annotations
import os, torch, random, json
from dataclasses import dataclass
from typing import Any, List, Dict
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    TrainerCallback,
)
from peft import LoraConfig, get_peft_model, TaskType

# ──────────────────────────────────────────────────────────────
# 1) 환경 설정
SEED          = 42
MODEL_DIR     = "/home/temp_id/LLM/models--google--gemma-3-12b-it/snapshots/96b6f1eccf38110c56df3a15bffe176da04bfd80"
DATA_PATH     = "/home/temp_id/LLM/budda_output_0828_cleaned.jsonl"
OUTPUT_DIR    = "./gemma3_lora_fixed"
MAX_LEN       = 512
GRAD_ACCUM    = 8
PER_DEVICE_BS = 2
LEARNING_RATE = 5e-5

random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

# ──────────────────────────────────────────────────────────────
# 2) 토크나이저 설정
print("[+] 토크나이저 로딩…")
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, use_fast=True)
    print("[+] fast tokenizer 로드 완료")
except Exception as e:
    print(f"[!] fast tokenizer 실패 → slow로 폴백: {e}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, use_fast=False)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.truncation_side = "right"

# ──────────────────────────────────────────────────────────────
# 3) 데이터 전처리 함수들
def create_conversation(prompt: str, completion: str) -> List[Dict[str, str]]:
    """prompt-completion 쌍을 Gemma chat 형식으로 변환"""
    return [
        {"role": "user", "content": prompt.strip()},
        {"role": "assistant", "content": completion.strip()}
    ]

def format_example_for_training(example: Dict[str, str]) -> str:
    """학습용 전체 대화 텍스트 생성"""
    conversation = create_conversation(example["prompt"], example["completion"])
    return tokenizer.apply_chat_template(
        conversation,
        tokenize=False,
        add_generation_prompt=False
    )

def format_prompt_only(example: Dict[str, str]) -> str:
    """프롬프트만 포함한 텍스트 생성 (마스킹 경계 계산용)"""
    conversation = [{"role": "user", "content": example["prompt"].strip()}]
    return tokenizer.apply_chat_template(
        conversation,
        tokenize=False,
        add_generation_prompt=True
    )

def preprocess_function(examples):
    """배치 전처리 함수"""
    batch_size = len(examples["prompt"])
    # 디버그 로그
    # print(f"[DEBUG] Preprocessing batch of {batch_size} examples")

    # 전체 대화와 프롬프트만 텍스트 생성
    full_texts = [
        format_example_for_training({"prompt": p, "completion": c})
        for p, c in zip(examples["prompt"], examples["completion"])
    ]
    prompt_texts = [
        format_prompt_only({"prompt": p, "completion": c})
        for p, c in zip(examples["prompt"], examples["completion"])
    ]

    # 토크나이징
    full_encoded = tokenizer(
        full_texts,
        truncation=True,
        max_length=MAX_LEN,
        padding=False,
        add_special_tokens=False
    )
    prompt_encoded = tokenizer(
        prompt_texts,
        truncation=True,
        max_length=MAX_LEN,
        padding=False,
        add_special_tokens=False
    )

    # 라벨 생성 (프롬프트 부분은 -100으로 마스킹)
    labels = []
    for i in range(batch_size):
        full_ids = full_encoded["input_ids"][i]
        prompt_ids = prompt_encoded["input_ids"][i]

        label = full_ids.copy()
        prompt_len = min(len(prompt_ids), len(full_ids))
        for j in range(prompt_len):
            label[j] = -100
        labels.append(label)

    return {
        "input_ids": full_encoded["input_ids"],
        "attention_mask": full_encoded["attention_mask"],
        "labels": labels
    }

# ──────────────────────────────────────────────────────────────
# 4) 데이터셋 로드 및 전처리
print("[+] 데이터셋 로드 중…")
raw_dataset = load_dataset("json", data_files={"train": DATA_PATH})
print(f"[INFO] 원본 데이터 개수: {len(raw_dataset['train'])}")

split_dataset = raw_dataset["train"].train_test_split(test_size=0.1, seed=SEED)
train_dataset = split_dataset["train"]
eval_dataset = split_dataset["test"]
print(f"[INFO] Train: {len(train_dataset)}, Eval: {len(eval_dataset)}")

print("[+] 데이터 전처리 중…(train)")
train_dataset = train_dataset.map(
    preprocess_function,
    batched=True,
    remove_columns=train_dataset.column_names,
    desc="전처리 중(train)"
)
print(f"[INFO] 전처리 후 Train: {len(train_dataset)}")

print("[+] 데이터 전처리 중…(eval)")
eval_dataset = eval_dataset.map(
    preprocess_function,
    batched=True,
    remove_columns=eval_dataset.column_names,
    desc="전처리 중(eval)"
)
print(f"[INFO] 전처리 후 Eval: {len(eval_dataset)}")

if len(train_dataset) == 0:
    raise RuntimeError("전처리 후 학습 데이터가 0개입니다. 전처리/입력 포맷을 확인하세요.")

# ──────────────────────────────────────────────────────────────
# 5) 데이터 콜레이터
@dataclass
class DataCollatorForSupervisedDataset:
    tokenizer: Any
    pad_to_multiple_of: int = 8

    def __call__(self, instances):
        max_len = max(len(instance["input_ids"]) for instance in instances)
        if self.pad_to_multiple_of:
            max_len = ((max_len + self.pad_to_multiple_of - 1)
                       // self.pad_to_multiple_of) * self.pad_to_multiple_of

        input_ids, attention_mask, labels = [], [], []
        for instance in instances:
            ids = instance["input_ids"]
            att = instance["attention_mask"]
            lab = instance["labels"]
            pad_len = max_len - len(ids)

            input_ids.append(ids + [self.tokenizer.pad_token_id] * pad_len)
            attention_mask.append(att + [0] * pad_len)
            labels.append(lab + [-100] * pad_len)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

data_collator = DataCollatorForSupervisedDataset(tokenizer=tokenizer)

# ──────────────────────────────────────────────────────────────
# 6) 모델 로드 및 LoRA 설정
print("[+] 4-bit QLoRA 모델 로딩…")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
)

if torch.cuda.is_available():
    torch.cuda.empty_cache()

model = AutoModelForCausalLM.from_pretrained(
    MODEL_DIR,
    torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,  # 일부 버전 경고: 무시 가능
    device_map={"": 0},
    quantization_config=bnb_config,
    attn_implementation="eager",  # flash_attn 미사용
)

# 훈련 관련 설정
model.gradient_checkpointing_enable()
model.enable_input_require_grads()
# gradient checkpointing 시 권장
if getattr(model, "config", None) is not None:
    model.config.use_cache = False

# LoRA 설정
peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ],
)
model = get_peft_model(model, peft_config)
model.print_trainable_parameters()

# ──────────────────────────────────────────────────────────────
# 7) 학습 인자 설정
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=2,
    per_device_train_batch_size=PER_DEVICE_BS,
    per_device_eval_batch_size=PER_DEVICE_BS,
    gradient_accumulation_steps=GRAD_ACCUM,
    learning_rate=LEARNING_RATE,
    optim="paged_adamw_8bit",
    warmup_ratio=0.03,
    lr_scheduler_type="cosine",

    # 로깅 및 평가
    logging_strategy="steps",
    logging_steps=50,
    logging_first_step=True,
    eval_strategy="steps",
    eval_steps=200,

    # 저장
    save_strategy="steps",
    save_steps=200,
    save_total_limit=3,

    # 혼합 정밀도
    bf16=False,
    fp16=True,

    # 기타
    report_to=["tensorboard"],
    seed=SEED,
    dataloader_drop_last=False,
    remove_unused_columns=False,
)

# ──────────────────────────────────────────────────────────────
# 8) 콜백 클래스
class PrintLossCallback(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            print(f"[Step {state.global_step}] Loss: {logs['loss']:.6f}")

# ──────────────────────────────────────────────────────────────
# 9) Trainer 설정
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    data_collator=data_collator,
    callbacks=[PrintLossCallback()],
)

# ──────────────────────────────────────────────────────────────
# 10) 학습 전 검증 + 스텝 수 확인
def test_single_batch():
    """단일 배치로 마스킹이 올바르게 되었는지 확인"""
    from torch.utils.data import DataLoader
    test_loader = DataLoader(train_dataset, batch_size=1, collate_fn=data_collator)
    batch = next(iter(test_loader))
    batch = {k: v.to(model.device) for k, v in batch.items()}
    model.eval()
    with torch.no_grad():
        outputs = model(**batch)
    print(f"[테스트] 배치 Loss: {outputs.loss:.6f}")
    print(f"[테스트] 학습 대상 토큰 수: {(batch['labels'] != -100).sum().item()}")
    input_text = tokenizer.decode(batch["input_ids"][0], skip_special_tokens=False)
    print(f"[테스트] 입력 텍스트 샘플:\n{input_text[:200]}...")

print("[+] 학습 전 배치 테스트…")
test_single_batch()

# 스텝 수(대략) 출력
from torch.utils.data import DataLoader
_tmp_loader = DataLoader(train_dataset, batch_size=PER_DEVICE_BS, collate_fn=data_collator)
steps_per_epoch = max(1, (len(_tmp_loader) + GRAD_ACCUM - 1) // GRAD_ACCUM)
print(f"[INFO] steps_per_epoch(대략)={steps_per_epoch}, len(train_loader)={len(_tmp_loader)}")

# ──────────────────────────────────────────────────────────────
# 11) 학습 실행
if __name__ == "__main__":
    print("[+] LoRA 파인튜닝 시작!")

    # Workaround for accelerate/transformers version compatibility issue
    if not hasattr(trainer.accelerator, 'parallelism_config'):
        trainer.accelerator.parallelism_config = None

    trainer.train()

    # 모델 저장
    trainer.save_model()
    trainer.save_state()
    print(f"[✓] 학습 완료! 모델 저장됨: {OUTPUT_DIR}")

    # 간단한 추론 테스트
    model.eval()
    test_prompt = "108배는 무엇인가요?"
    conversation = [{"role": "user", "content": test_prompt}]
    prompt_text = tokenizer.apply_chat_template(
        conversation, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=200,     # 응답이 중간에 끊기면 더 늘리세요
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )

    generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    response = tokenizer.decode(generated_tokens, skip_special_tokens=True)

    print("\n[추론 테스트]")
    print(f"질문: {test_prompt}")
    print(f"응답: {response}")
