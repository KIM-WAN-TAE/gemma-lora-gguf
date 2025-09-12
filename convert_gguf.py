import os
import sys
import subprocess
import shutil
from llama_cpp import Llama

# ====== 경로 설정 ======
LLAMA_CPP_DIR = "/home/temp_id/llama.cpp"
CONVERT_SCRIPT = os.path.join(LLAMA_CPP_DIR, "convert_hf_to_gguf.py")

# quantize 실행파일 후보들 (버전에 따라 이름/위치가 다를 수 있음)
QUANT_CANDIDATES = [
    os.path.join(LLAMA_CPP_DIR, "build", "bin", "llama-quantize"),
    os.path.join(LLAMA_CPP_DIR, "build", "bin", "quantize"),
    shutil.which("llama-quantize") or "",  # PATH에 있다면
    shutil.which("quantize") or "",
]
QUANT_BIN = next((p for p in QUANT_CANDIDATES if p and os.path.exists(p)), None)

# ====== 모델 입출력 ======
SRC_MODEL = "/home/temp_id/sLLM/gemma3-12b-it-buddha-merged_0910"             # HF 형식 병합 모델 폴더
TEMP_FILE = "./gemma3-f16.gguf"           # 중간 산출물(F16 GGUF)
OUT_FILE  = "./gemma3-0910_budda.gguf"  # 최종 양자화 GGUF

# ====== Step 0: quantize 바이너리 확인 ======
if QUANT_BIN is None:
    print("❌ quantize 실행파일을 찾지 못했습니다.")
    print("   먼저 빌드하세요:")
    print("     cd /home/temp_id/llama.cpp && mkdir -p build && cd build")
    print("     cmake .. -DLLAMA_CUBLAS=ON  # GPU 사용 시")
    print("     cmake --build . -j")
    sys.exit(1)

# 실행 권한 보정
if not os.access(QUANT_BIN, os.X_OK):
    os.chmod(QUANT_BIN, 0o755)

print("🔎 using quantize binary ->", QUANT_BIN)

# ====== Step 1: HF -> F16 GGUF 변환 ======
print("🚀 Step 1: Hugging Face 모델을 F16 GGUF로 변환 시작")
cmd_convert = [
    sys.executable, CONVERT_SCRIPT,
    SRC_MODEL,
    "--outfile", TEMP_FILE,
    "--outtype", "f16",         # F16으로 변환
]
result = subprocess.run(cmd_convert, capture_output=True, text=True)
if result.returncode != 0:
    print("❌ 변환 실패. STDOUT / STDERR 확인")
    print(f"====== STDOUT ======\n{result.stdout}\n====== STDERR ======\n{result.stderr}")
    sys.exit(1)
print(f"✅ F16 변환 완료: {TEMP_FILE}")

# ====== Step 2: F16 -> Q4_K_M 양자화 ======
print("\n🚀 Step 2: F16 GGUF 파일을 Q4_K_M으로 양자화 시작")
cmd_quantize = [
    QUANT_BIN,
    TEMP_FILE,
    OUT_FILE,
    "Q4_K_M",                   # 양자화 타입
]
result = subprocess.run(cmd_quantize, capture_output=True, text=True)
if result.returncode != 0:
    print("❌ 양자화 실패. STDOUT / STDERR 확인")
    print(f"====== STDOUT ======\n{result.stdout}\n====== STDERR ======\n{result.stderr}")
    sys.exit(1)
print(f"✅ 양자화 완료: {OUT_FILE}")

# ====== Step 3: 변환된 GGUF 로드 테스트 ======
print("\n🚀 변환된 GGUF 로드 테스트")
if not os.path.isfile(OUT_FILE):
    print("❌ 변환된 GGUF 파일을 찾을 수 없습니다.")
    sys.exit(1)

# GPU 전체 오프로딩: n_gpu_layers=-1 (GPU 빌드 필요)
llm = Llama(model_path=OUT_FILE, n_ctx=4096, n_gpu_layers=-1)

prompt = "Who is Mariya Sha?\n"
# llama_cpp 최신 API 호환: create_completion 사용 권장
resp = llm.create_completion(prompt=prompt, max_tokens=48, temperature=0.0)
print("\n====== 모델 출력 ======")
print(resp["choices"][0]["text"])
print("=======================")
