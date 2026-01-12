"""
Dataset utilities for A.X-4.0-Light fine-tuning.
"""

import json
from pathlib import Path
from typing import List, Dict, Any, Optional, Union

from datasets import Dataset, load_dataset
from torch.utils.data import Dataset as TorchDataset


class ChatDataset(TorchDataset):
    """
    Chat dataset for fine-tuning language models.
    
    Supports the chat format used by A.X-4.0-Light:
    [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]
    """
    
    def __init__(
        self,
        data: List[Dict[str, Any]],
        tokenizer,
        max_length: int = 2048,
    ):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.data[idx]
        messages = item.get("messages", item.get("conversations", []))
        
        # Apply chat template
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )
        
        # Tokenize
        encodings = self.tokenizer(
            text,
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        
        return {
            "input_ids": encodings["input_ids"].squeeze(0),
            "attention_mask": encodings["attention_mask"].squeeze(0),
            "labels": encodings["input_ids"].squeeze(0).clone(),
        }


def load_chat_dataset(
    file_path: Union[str, Path],
    tokenizer=None,
    max_length: int = 2048,
    split: Optional[str] = None,
) -> Dataset:
    """
    Load a chat dataset from a file.
    
    Supports:
    - JSONL files with {"messages": [...]} format
    - JSON files with list of conversations
    - HuggingFace datasets
    
    Args:
        file_path: Path to the dataset file or HuggingFace dataset name
        tokenizer: Optional tokenizer for processing
        max_length: Maximum sequence length
        split: Dataset split (for HuggingFace datasets)
    
    Returns:
        HuggingFace Dataset object
    """
    file_path = Path(file_path) if isinstance(file_path, str) else file_path
    
    if file_path.exists():
        # Load from local file
        if file_path.suffix == ".jsonl":
            data = []
            with open(file_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        data.append(json.loads(line))
            dataset = Dataset.from_list(data)
        elif file_path.suffix == ".json":
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                dataset = Dataset.from_list(data)
            else:
                dataset = Dataset.from_dict(data)
        else:
            raise ValueError(f"Unsupported file format: {file_path.suffix}")
    else:
        # Try loading from HuggingFace Hub
        dataset = load_dataset(str(file_path), split=split)
    
    return dataset


def create_chat_dataset(
    examples: List[Dict[str, Any]],
    tokenizer,
    max_length: int = 2048,
) -> Dataset:
    """
    Create a chat dataset from a list of examples.
    
    Args:
        examples: List of conversation examples with "messages" key
        tokenizer: Tokenizer for processing
        max_length: Maximum sequence length
    
    Returns:
        HuggingFace Dataset object
    """
    
    def process_example(example):
        messages = example.get("messages", example.get("conversations", []))
        
        # Apply chat template
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )
        
        return {"text": text}
    
    dataset = Dataset.from_list(examples)
    dataset = dataset.map(process_example)
    
    return dataset


def format_instruction(
    instruction: str,
    input_text: Optional[str] = None,
    output_text: Optional[str] = None,
) -> List[Dict[str, str]]:
    """
    Format an instruction-input-output triplet into chat format.
    
    Args:
        instruction: The instruction or task description
        input_text: Optional input context
        output_text: Optional expected output
    
    Returns:
        List of message dictionaries
    """
    if input_text:
        user_content = f"{instruction}\n\n입력:\n{input_text}"
    else:
        user_content = instruction
    
    messages = [{"role": "user", "content": user_content}]
    
    if output_text:
        messages.append({"role": "assistant", "content": output_text})
    
    return messages


def create_sample_dataset(output_path: Union[str, Path], num_samples: int = 10):
    """
    Create a sample dataset for testing.
    
    Args:
        output_path: Path to save the sample dataset
        num_samples: Number of samples to generate
    """
    samples = [
        {
            "messages": [
                {"role": "user", "content": "한국의 수도는 어디인가요?"},
                {"role": "assistant", "content": "한국의 수도는 서울입니다. 서울은 대한민국의 정치, 경제, 문화의 중심지로, 약 1,000만 명의 인구가 거주하고 있습니다."}
            ]
        },
        {
            "messages": [
                {"role": "system", "content": "당신은 친절한 한국어 AI 어시스턴트입니다."},
                {"role": "user", "content": "인공지능이란 무엇인가요?"},
                {"role": "assistant", "content": "인공지능(AI)은 인간의 학습, 추론, 인식 등의 지능적 행동을 컴퓨터가 모방할 수 있도록 하는 기술입니다. 기계학습, 딥러닝 등의 방법을 통해 데이터에서 패턴을 학습하고, 이를 바탕으로 예측이나 결정을 내릴 수 있습니다."}
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "Python으로 피보나치 수열을 구현하는 코드를 작성해주세요."},
                {"role": "assistant", "content": "다음은 Python으로 피보나치 수열을 구현하는 여러 가지 방법입니다:\n\n```python\n# 방법 1: 재귀\ndef fibonacci_recursive(n):\n    if n <= 1:\n        return n\n    return fibonacci_recursive(n-1) + fibonacci_recursive(n-2)\n\n# 방법 2: 반복문\ndef fibonacci_iterative(n):\n    if n <= 1:\n        return n\n    a, b = 0, 1\n    for _ in range(2, n + 1):\n        a, b = b, a + b\n    return b\n\n# 사용 예시\nfor i in range(10):\n    print(fibonacci_iterative(i), end=' ')\n# 출력: 0 1 1 2 3 5 8 13 21 34\n```"}
            ]
        },
    ]
    
    # Extend with more variations
    additional_samples = [
        {
            "messages": [
                {"role": "user", "content": "오늘 날씨가 어떤가요?"},
                {"role": "assistant", "content": "죄송합니다만, 저는 실시간 날씨 정보에 접근할 수 없습니다. 날씨 정보는 기상청 웹사이트나 날씨 앱을 통해 확인하시는 것이 정확합니다."}
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "김치 만드는 방법을 알려주세요."},
                {"role": "assistant", "content": "김치 만드는 기본적인 방법을 알려드리겠습니다:\n\n1. **재료 준비**: 배추, 굵은 소금, 무, 쪽파, 마늘, 생강, 고춧가루, 젓갈\n\n2. **배추 절이기**: 배추를 4등분하여 굵은 소금에 8-10시간 절임\n\n3. **양념 만들기**: 고춧가루, 다진 마늘, 생강, 젓갈, 채 썬 무를 섞어 양념장 제작\n\n4. **버무리기**: 절인 배추 사이사이에 양념을 골고루 발라줌\n\n5. **숙성**: 상온에서 1-2일 숙성 후 냉장 보관\n\n맛있는 김치 만드세요! 🥬"}
            ]
        },
    ]
    
    samples.extend(additional_samples)
    
    # Repeat to reach desired sample count
    while len(samples) < num_samples:
        samples.extend(samples[:num_samples - len(samples)])
    
    samples = samples[:num_samples]
    
    # Save to file
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, "w", encoding="utf-8") as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")
    
    print(f"Created sample dataset with {len(samples)} examples at {output_path}")
    return samples
