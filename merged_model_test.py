"""
병합된 Gemma-3 12B 모델용 최종 추론 스크립트 (간결한 답변 버전)
- 4-bit 양자화 로딩으로 VRAM 사용량 최적화
- PAD 토큰 문제 해결 코드 포함 (핵심)
- Gemma 채팅 템플릿을 사용한 안정적인 프롬프팅
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import time

# --- 설정 ---
MERGED_MODEL_PATH = "/home/temp_id/sLLM/gemma3-12b-it-buddha-merged_0910" 

def main():
    print("="*50)
    print("🚀 병합된 파인튜닝 모델 추론 테스트")
    print(f"모델 경로: {MERGED_MODEL_PATH}")
    print("="*50)

    try:
        # --- 1. 토크나이저 로드 및 PAD 토큰 설정 (핵심!) ---
        print("[1/4] 토크나이저 로딩 및 설정...")
        tokenizer = AutoTokenizer.from_pretrained(MERGED_MODEL_PATH)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            print(f"  [✓] PAD 토큰을 EOS 토큰으로 설정했습니다.")
        
        # --- 2. 4-bit 양자화로 모델 로드 ---
        print("[2/4] 4-bit 양자화 모델 로딩 (시간이 다소 걸릴 수 있습니다)...")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16
        )
        model = AutoModelForCausalLM.from_pretrained(
            MERGED_MODEL_PATH,
            quantization_config=bnb_config,
            device_map="auto",
            torch_dtype=torch.bfloat16,
            attn_implementation="eager"
        )
        model.eval()
        print(f"  [✓] 모델 로딩 완료!")

        # --- 3. 모델 설정 동기화 ---
        print("[3/4] 모델-토크나이저 설정 동기화...")
        model.config.pad_token_id = tokenizer.pad_token_id
        model.generation_config.pad_token_id = tokenizer.pad_token_id
        print("  [✓] 동기화 완료!")

        print("[4/4] 추론 준비 완료. 대화형 모드를 시작합니다.")
        print("="*50)
        print("(종료하시려면 '종료' 또는 'quit'을 입력하세요)")

        # --- [수정] 1. 줄바꿈 토큰을 문장 종료 토큰으로 추가 ---
        # 모델이 새 문단을 시작하려고 할 때 생성을 멈추도록 설정합니다.
        newline_token_id = tokenizer.encode("\n", add_special_tokens=False)[0]
        stop_token_ids = [tokenizer.eos_token_id, newline_token_id]
        print(f"  [✓] 문장 종료 토큰 설정 완료 (기본 EOS + 줄바꿈)")
        # --------------------------------------------------------

        # --- 4. 대화형 추론 루프 ---
        while True:
            prompt = input("\n🤔 질문: ")
            if prompt.lower() in ["종료", "quit", "exit"]:
                print("프로그램을 종료합니다.")
                break
            if not prompt.strip():
                continue

            messages = [{"role": "user", "content": prompt}]
            prompt_text = tokenizer.apply_chat_template(
                messages, 
                tokenize=False, 
                add_generation_prompt=True
            )
            inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)

            start_time = time.time()
            
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=512,
                    do_sample=False,
                    # --- [수정] 2. 위에서 설정한 종료 토큰 리스트를 적용 ---
                    eos_token_id=stop_token_ids
                    # ----------------------------------------------------
                )
            
            response_ids = outputs[0][inputs.input_ids.shape[-1]:]
            response = tokenizer.decode(response_ids, skip_special_tokens=True)
            
            end_time = time.time()
            
            print("\n💡 답변:")
            print(response.strip())
            print(f"--- (생성 시간: {end_time - start_time:.2f}초) ---")

    except Exception as e:
        print(f"\n[오류 발생] {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()

