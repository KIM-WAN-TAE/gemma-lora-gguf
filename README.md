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

[아키텍처](#시스템-아키텍처) · [빠른 실행](#빠른-실행)

<a name="system-architecture"></a>

## 시스템 아키텍처

**한국어** · [English](README.en.md#system-architecture)

Gemma는 질문과 답변을 모두 읽지만 **답변 토큰에서만 학습 오차를 계산**합니다. 길이 제한으로 답변이 전부 잘린 대화는 제외하고, 학습한 LoRA 가중치는 기본 모델에 합쳐 로컬 실행용 파일 하나로 만듭니다.

[![Gemma 3 · 답변 토큰 학습과 GGUF 배포](docs/architecture/system.ko.svg)](docs/architecture/system.ko.svg)

<details>
<summary>단계별 동작 설명</summary>

1. **학습 대상 분리** · 질문만 변환한 토큰이 전체 대화의 시작 부분과 일치하는지 확인합니다. 질문 위치의 정답을 `-100`으로 바꾸면 모델은 질문을 읽되 답변에서만 오차를 계산합니다.
2. **어댑터 학습** · 길이를 제한한 뒤 답변 토큰이 하나도 남지 않은 예시는 버립니다. 남은 대화로 Gemma 3 12B에 붙인 작은 LoRA 가중치를 학습합니다.
3. **병합과 비교** · 기본 모델에 어댑터를 연결해 바로 추론하거나 두 가중치를 합쳐 독립 모델을 만듭니다. 같은 질문을 양쪽에 넣으면 병합 과정에서 답변이 달라졌는지 확인할 수 있습니다.
4. **로컬 배포** · 병합한 모델을 F16 GGUF로 변환한 뒤 Q4_K_M으로 양자화합니다. 로컬 실행기는 이 파일을 읽으므로 어댑터를 따로 불러올 필요가 없습니다.

</details>

<details>
<summary>세부 처리 흐름 보기 · Mermaid</summary>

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
<summary>관련 소스와 인터페이스</summary>

| 구성 요소 | 입력 | 처리와 출력 |
| --- | --- | --- |
| [정답 구성](supervision.py) | 전체 토큰과 질문 토큰 | 질문 두 토큰에 대한 정답은 `-100` 두 개로 채웁니다. |
| [학습](train_lora.py) | 질문을 제외한 정답 | 길이 제한 후 답변이 남은 예제에서만 오차를 계산합니다. |
| [내보내기](convert_gguf.py) | 병합한 체크포인트 | F16 중간 파일을 만든 뒤 양자화합니다. 같은 질문으로 변환 전후를 비교하세요. |

[`supervision.py`](supervision.py) · [`train_lora.py`](train_lora.py) · [`convert_gguf.py`](convert_gguf.py) · [`merge_adapter.py`](merge_adapter.py)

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
