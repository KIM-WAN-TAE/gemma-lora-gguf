**한국어** · [English](README.en.md)　 /　[전체 프로젝트](https://github.com/KIM-WAN-TAE)　 /　[CI](https://github.com/KIM-WAN-TAE/gemma-lora-gguf/actions/workflows/checks.yml)

# Gemma 3 12B | 봉은사 안내 로봇

방문객이 묻는 불교 용어와 공간 안내 질문에 답할 수 있도록 대화 예시를 정리하고 Gemma 3 12B에 LoRA를 적용했습니다. 이 저장소는 대화 모델 학습부터 로컬 추론용 GGUF 변환까지를 다룹니다.

## System architecture

The training script masks prompt tokens and discards examples without an answer. Only the merged checkpoint enters GGUF conversion.

[![Completion-only LoRA training and GGUF export](docs/architecture/system.svg)](docs/architecture/system.svg)

<details>
<summary>View the Mermaid diagram</summary>

```mermaid
flowchart TB
    A(["JSONL · Prompt + completion"])
    B["Chat template + tokenizer · Encode prompt and full conversation"]
    C{"completion_labels · Nonempty prompt matches prefix?"}
    D(["ValueError · Prefix mismatch"])
    E["has_target · Prompt = −100 · keep answer tokens"]
    G["Gemma 3 · 12B + LoRA · train_lora.py · completion-only loss"]
    H(["Inference with adapter · inference_lora.py"])
    I["merge_adapter.py · Base model + LoRA"]
    J(["Merged inference · inference_merged.py"])
    K(["GGUF export · F16 → Q4_K_M"])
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

### Component interfaces

| Component | Input | Output and design decision |
| --- | --- | --- |
| [Supervision](supervision.py) | Full IDs and prompt IDs | For `[11,12,31,32]` and `[11,12]`, labels become `[-100,-100,31,32]`. These are illustrative token IDs. |
| [Training](train_lora.py) | Masked examples | Only answer positions contribute to the objective. Truncation can leave no target tokens. |
| [Export](convert_gguf.py) | Merged checkpoint | Create the F16 intermediate before quantization. Compare the same question across adapter, merged and quantized models. |

## 정답이 남아 있는지 확인하기

같은 질문이라도 잘린 문장에 답변 토큰이 남지 않으면 학습에서 제외합니다. 토큰 번호는 설명용입니다.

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

## 학습에서 배포까지

| 단계 | 설계 |
| --- | --- |
| [전처리](supervision.py) | 대화 전체의 앞부분이 질문 토큰과 일치하는지 검사합니다. 질문과 패딩은 `-100`으로 마스킹하고, 잘려서 정답이 사라진 샘플을 제외합니다. |
| [학습](train_lora.py) | JSONL의 `prompt`와 `completion`을 채팅 템플릿에 넣습니다. 시드 42, 90/10 분할, 최대 512 토큰, 2 epoch 설정입니다. |
| [어댑터 추론](inference_lora.py) · [병합](merge_adapter.py) | 어댑터를 독립적으로 확인한 뒤 CPU에서 기본 모델에 병합합니다. |
| [배포](convert_gguf.py) | llama.cpp로 F16 중간 파일을 만들고 Q4_K_M으로 양자화합니다. [병합본 추론](inference_merged.py)과 별도로 비교할 수 있습니다. |

경로는 [paths.py](paths.py)에서 관리합니다. `MODEL_DIR`, `DATA_PATH`, `ADAPTER_DIR`, `MERGED_DIR`로 교체할 수 있습니다. 학습에는 접근 권한이 있는 모델, 자체 JSONL, CUDA 환경과 PyTorch·Transformers·PEFT·Datasets·bitsandbytes가 필요합니다. 데이터와 가중치는 배포하지 않습니다. 응답 정확도나 지연 시간의 정량 비교는 포함하지 않습니다.

## 로컬 검증

```bash
python3 -m unittest discover -s tests -v
python3 convert_gguf.py --help
```
