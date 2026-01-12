# TRAITHON2025

SKT A.X-4.0-Light 모델을 활용한 파인튜닝 프로젝트

## 📋 프로젝트 개요

본 프로젝트는 [SKT A.X-4.0-Light](https://huggingface.co/skt/A.X-4.0-Light) 모델을 기반으로 한 파인튜닝 실험 및 활용을 위한 코드베이스입니다.

### A.X-4.0-Light 모델 특징
- **모델 크기**: 7B 파라미터 (Lightweight 버전)
- **기반 모델**: Qwen2.5
- **컨텍스트 길이**: 최대 16,384 토큰
- **라이선스**: Apache 2.0
- **주요 특징**:
  - 한국어 KMMLU 벤치마크 64.15점 달성
  - GPT-4o 대비 약 33% 적은 토큰 사용
  - 한국 문화 이해력 (CLIcK 68.05점)

## 🗂️ 프로젝트 구조

```
traithon/
├── README.md                 # 프로젝트 설명
├── requirements.txt          # Python 의존성
├── setup.py                  # 패키지 설치 설정
├── .gitignore               # Git 제외 파일
├── configs/                  # 설정 파일
│   └── training_config.yaml  # 학습 설정
├── src/                      # 소스 코드
│   ├── __init__.py
│   ├── data/                 # 데이터 처리
│   │   ├── __init__.py
│   │   └── dataset.py
│   ├── model/                # 모델 관련
│   │   ├── __init__.py
│   │   └── loader.py
│   └── training/             # 학습 관련
│       ├── __init__.py
│       ├── trainer.py
│       └── utils.py
├── scripts/                  # 실행 스크립트
│   ├── train.py              # 학습 스크립트
│   ├── inference.py          # 추론 스크립트
│   └── evaluate.py           # 평가 스크립트
├── notebooks/                # Jupyter 노트북
│   └── quickstart.ipynb      # 빠른 시작 가이드
├── data/                     # 데이터 디렉토리
│   └── .gitkeep
└── outputs/                  # 출력 디렉토리
    └── .gitkeep
```

## 🚀 빠른 시작

### 1. 환경 설정

```bash
# 레포지토리 클론
git clone https://github.com/jhkang-rsrch/TRAITHON2025.git
cd TRAITHON2025

# 가상환경 생성 (권장)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 또는
# venv\Scripts\activate  # Windows

# 의존성 설치
pip install -r requirements.txt
```

### 2. 모델 다운로드 및 추론

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "skt/A.X-4.0-Light"
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)
tokenizer = AutoTokenizer.from_pretrained(model_name)

messages = [
    {"role": "user", "content": "한국의 수도는 어디인가요?"}
]

input_ids = tokenizer.apply_chat_template(
    messages, 
    add_generation_prompt=True, 
    return_tensors="pt"
).to(model.device)

output = model.generate(input_ids, max_new_tokens=128, do_sample=False)
response = tokenizer.decode(output[0][len(input_ids[0]):], skip_special_tokens=True)
print(response)
```

### 3. 파인튜닝 실행

```bash
# 기본 파인튜닝
python scripts/train.py --config configs/training_config.yaml

# LoRA 파인튜닝 (권장 - 메모리 효율적)
python scripts/train.py --config configs/training_config.yaml --use_lora
```

## 🔧 파인튜닝 방법

### LoRA (Low-Rank Adaptation)
- 메모리 효율적인 파인튜닝 방법
- 원본 모델 가중치를 고정하고 저차원 어댑터만 학습
- 적은 GPU 메모리로 파인튜닝 가능

### QLoRA (Quantized LoRA)
- 4비트 양자화 + LoRA 조합
- 더욱 적은 메모리 사용
- 단일 GPU에서 7B 모델 파인튜닝 가능

## 📊 하드웨어 요구사항

| 방법 | GPU 메모리 | 권장 GPU |
|------|-----------|----------|
| Full Fine-tuning | 40GB+ | A100 80GB |
| LoRA | 16GB+ | RTX 4090, A100 40GB |
| QLoRA (4-bit) | 8GB+ | RTX 3090, RTX 4080 |

## 📝 데이터셋 형식

학습 데이터는 JSON Lines 형식으로 준비합니다:

```jsonl
{"messages": [{"role": "user", "content": "질문"}, {"role": "assistant", "content": "답변"}]}
{"messages": [{"role": "system", "content": "시스템 프롬프트"}, {"role": "user", "content": "질문"}, {"role": "assistant", "content": "답변"}]}
```

## 🤝 기여 방법

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 라이선스

이 프로젝트는 Apache 2.0 라이선스를 따릅니다.

## 🔗 참고 자료

- [A.X-4.0-Light HuggingFace](https://huggingface.co/skt/A.X-4.0-Light)
- [SKT A.X GitHub](https://github.com/SKT-AI/A.X-4.0)
- [A.X Chat Demo](https://sktax.chat/chat)
- [PEFT Library](https://github.com/huggingface/peft)
- [TRL Library](https://github.com/huggingface/trl)

## 📬 문의

- 프로젝트 관련 문의: GitHub Issues
- A.X 모델 관련 문의: a.x@sk.com
