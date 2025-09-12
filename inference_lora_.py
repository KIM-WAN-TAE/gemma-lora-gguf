"""
초고속 LoRA 추론 테스트
목표: 1초 이하 추론 시간 달성
이게 성공적으로 대답 뱉는 버전
"""

from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
import torch
import time
import gc

# 경로 설정
BASE_MODEL_PATH = "/home/temp_id/LLM/models--google--gemma-3-12b-it/snapshots/96b6f1eccf38110c56df3a15bffe176da04bfd80"
ADAPTER_PATH = "/home/temp_id/sLLM/gemma3_lora_fixed/checkpoint-1062"

# 전역 캐시
_cached_model = None
_cached_tokenizer = None

def load_model_ultra_fast():
    """초고속 LoRA 모델 로드"""
    global _cached_model, _cached_tokenizer
    
    if _cached_model is not None:
        print("[CACHE] 캐시된 모델 사용")
        return _cached_model, _cached_tokenizer
    
    print("[LOAD] 초고속 LoRA 모델 로딩...")
    start_time = time.time()
    
    # 메모리 정리
    torch.cuda.empty_cache()
    gc.collect()
    
    # 토크나이저 로드
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print(f"[✓] 토크나이저: {time.time() - start_time:.3f}초")
    
    # 초고속 4-bit 양자화 설정
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,  # bfloat16으로 더 빠르게
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=False  # 단순화
    )
    
    # 베이스 모델 로드
    model_start = time.time()
    try:
        base_model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_PATH,
            quantization_config=bnb_config,
            device_map="cuda:0",  # 단일 GPU 강제
            trust_remote_code=True,
            attn_implementation="eager",
            torch_dtype=torch.bfloat16
        )
        print(f"[✓] 베이스 모델: {time.time() - model_start:.3f}초")
        
        # LoRA 어댑터 로드
        adapter_start = time.time()
        model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
        print(f"[✓] LoRA 어댑터: {time.time() - adapter_start:.3f}초")
        
    except Exception as e:
        print(f"4-bit 로딩 실패: {e}")
        print("FP16 모드로 재시도...")
        # FP16 폴백
        base_model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_PATH,
            torch_dtype=torch.float16,
            device_map="cuda:0",
            trust_remote_code=True,
            attn_implementation="eager"
        )
        model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
        print(f"[✓] FP16 모델 로드: {time.time() - model_start:.3f}초")
    
    model.eval()
    
    # 컴파일 최적화 (PyTorch 2.0+)
    try:
        model = torch.compile(model, mode="reduce-overhead")
        print("[✓] 모델 컴파일 완료")
    except:
        print("[!] 컴파일 실패, 일반 모드 사용")
    
    total_time = time.time() - start_time
    print(f"[✓] 총 로드 시간: {total_time:.3f}초\n")
    
    _cached_model = model
    _cached_tokenizer = tokenizer
    
    return model, tokenizer

def generate_ultra_fast(model, tokenizer, prompt, max_new_tokens=128):
    """초고속 응답 생성 (1초 이하 목표)"""
    
    # 간단한 프롬프트 포맷 (템플릿 오버헤드 최소화)
    formatted_prompt = f"<bos><start_of_turn>user\n{prompt}<end_of_turn>\n<start_of_turn>model\n"
    
    # 초고속 토크나이징
    inputs = tokenizer(
        formatted_prompt,
        return_tensors="pt",
        max_length=512,  # 짧은 컨텍스트
        truncation=True,
        padding=False,
        add_special_tokens=False
    ).to(model.device)
    
    start_time = time.time()
    
    # 최적화된 생성 설정
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,  # Greedy (가장 빠름)
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            repetition_penalty=1.0,  # 반복 제거 비활성화
            early_stopping=True
        )
    
    # 응답 디코딩
    generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    response = tokenizer.decode(generated_tokens, skip_special_tokens=True)
    
    # <end_of_turn> 제거
    if "<end_of_turn>" in response:
        response = response.split("<end_of_turn>")[0]
    
    generation_time = time.time() - start_time
    token_count = len(generated_tokens)
    
    return response.strip(), generation_time, token_count

def main():
    print("⚡" + "="*50)
    print("초고속 LoRA 불교 AI (1초 이하 목표)")
    print("="*52)
    
    try:
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")
        
        # 모델 로드
        model, tokenizer = load_model_ultra_fast()
        
        # 워밍업
        print("[워밍업] GPU 준비 중...")
        warmup_start = time.time()
        _, _, _ = generate_ultra_fast(model, tokenizer, "테스트", max_new_tokens=128)
        print(f"[✓] 워밍업: {time.time() - warmup_start:.3f}초")
        
        # 벤치마크 테스트
        test_questions = [
            "108배란?",
            "연기법이란?", 
            "고통이란?"
        ]
        
        print(f"\n{'='*50}")
        print("⚡ 초고속 벤치마크")
        print(f"{'='*50}")
        
        total_time = 0
        total_tokens = 0
        
        for i, question in enumerate(test_questions, 1):
            print(f"\n[질문 {i}] {question}")
            print("-" * 30)
            
            response, gen_time, token_count = generate_ultra_fast(
                model, tokenizer, question, max_new_tokens=128
            )
            
            total_time += gen_time
            total_tokens += token_count
            tokens_per_sec = token_count / gen_time if gen_time > 0 else 0
            
            print(f"답변: {response[:100]}...")
            print(f"⏱️  {gen_time:.3f}초 | 🚀 {tokens_per_sec:.1f} 토큰/초")
        
        # 성능 요약
        avg_time = total_time / len(test_questions)
        avg_tokens_per_sec = total_tokens / total_time
        
        print(f"\n{'='*50}")
        print("📊 성능 요약")
        print(f"{'='*50}")
        print(f"평균 응답 시간: {avg_time:.3f}초")
        print(f"평균 토큰/초: {avg_tokens_per_sec:.1f}")
        
        if avg_time < 1.0:
            print("🎉 목표 달성: 1초 이하!")
        elif avg_time < 2.0:
            print("✅ 좋은 성능: 2초 이하")
        else:
            print("⚠️  추가 최적화 필요")
        
        # 간단한 대화형 모드
        print(f"\n{'='*50}")
        print("💬 빠른 테스트 모드")
        print("간단한 질문 3개를 입력하면 종료됩니다")
        print(f"{'='*50}")
        
        for i in range(3):
            try:
                user_input = input(f"\n질문 {i+1}: ").strip()
                if not user_input:
                    user_input = f"기본 질문 {i+1}"
                
                response, gen_time, token_count = generate_ultra_fast(
                    model, tokenizer, user_input, max_new_tokens=128
                )
                tokens_per_sec = token_count / gen_time if gen_time > 0 else 0
                
                print(f"답변: {response}")
                print(f"⚡ {gen_time:.3f}초 ({tokens_per_sec:.1f} 토큰/초)")
                
            except Exception as e:
                print(f"오류: {e}")
        
        print("\n🎉 테스트 완료")
        
    except Exception as e:
        print(f"❌ 오류: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()