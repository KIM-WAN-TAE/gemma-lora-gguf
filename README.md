**한국어** · [English](README.en.md)　 /　[전체 프로젝트](https://github.com/KIM-WAN-TAE?tab=repositories)　 /　[CI](https://github.com/KIM-WAN-TAE/gemma-lora-gguf/actions/workflows/checks.yml)

# Gemma 3 12B | 봉은사 안내 로봇

## 언제 사용하나요?

봉은사 안내 로봇이 방문객의 질문에 답하도록 Gemma 3 12B를 학습하고, 로컬 장비에서 실행할 수 있는 파일로 변환합니다. 전체 모델을 다시 학습하는 대신 작은 추가 가중치인 LoRA 어댑터를 학습합니다.

> **예시** · 질문이 두 토큰, 답변이 두 토큰이면 학습 정답은 `[-100, -100, 31, 32]`처럼 만듭니다. 모델은 질문을 읽지만 점수는 답변 두 토큰에서만 계산합니다.

## 핵심 기능과 동작 원리

| 기능별 코드 | 처리 방식과 결과 |
| --- | --- |
| [학습 데이터](supervision.py) | 질문이 전체 대화 앞부분과 정확히 일치하는지 확인합니다. 길이 제한으로 답변이 모두 사라진 샘플은 제외합니다. |
| [모델 조정](train_lora.py) | 답변 부분의 오차로 어댑터를 학습하고 병합 전후에 같은 질문을 넣어 변화를 비교합니다. |
| [로컬 배포](convert_gguf.py) | 병합한 모델을 GGUF로 변환한 뒤 Q4_K_M으로 양자화해 가중치 저장 공간을 줄입니다. |

**주요 기여** · 학습할 답변이 남아 있는지 모델을 불러오기 전에 검사할 수 있게 했습니다. 아래 검사는 데이터 처리 규칙을 확인하며 답변 품질은 따로 평가해야 합니다.

[아키텍처](#system-architecture) · [빠른 실행](#빠른-실행)

## System architecture

**Which words does the model learn to predict?** The training script masks the question and scores only the answer. If truncation removes the entire answer, it skips that example. After training, you can test the adapter directly or merge it into Gemma before converting to GGUF.

[![Completion-only LoRA training and GGUF export](docs/architecture/system.svg)](docs/architecture/system.svg)

<details>
<summary>View the Mermaid diagram</summary>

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
    classDef source fill:#f2f5f9,stroke:#728399,color:#2b435e,stroke-width:2px
    class A source
    classDef operation fill:#ebf4ff,stroke:#447bbc,color:#123f77,stroke-width:2px
    class B,G,I operation
    classDef decision fill:#fff5dc,stroke:#b7761a,color:#7a4505,stroke-width:2px
    class C,D,E decision
    classDef result fill:#e4f7f1,stroke:#238270,color:#085949,stroke-width:2px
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

## 빠른 실행

<details>
<summary>이 브랜치 내려받기</summary>

```bash
git clone --branch main --single-branch https://github.com/KIM-WAN-TAE/gemma-lora-gguf.git
cd gemma-lora-gguf
```

</details>

**Python 3.12** · 저장소 루트에서 실행합니다.

```bash
python3 -m unittest discover -s tests -v
python3 convert_gguf.py --help
```

3개 테스트가 통과하면 `OK`가 표시됩니다. 변환기 사용법까지 출력되며 모델을 읽지 않습니다.

### 실제 구동 조건과 순서

아래 경로를 설정하고 허가된 모델과 JSONL을 준비합니다. `python3 train_lora.py` → `python3 inference_lora.py` → `python3 merge_adapter.py` → `python3 inference_merged.py` 순으로 같은 질문을 비교한 뒤 `python3 convert_gguf.py --llama-dir /path/to/llama.cpp`로 내보냅니다.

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
