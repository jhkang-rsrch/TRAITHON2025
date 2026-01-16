#!/usr/bin/env python
"""
Clickbait Detection Evaluation Script for A.X-4.0-Light

이 스크립트는 A.X-4.0-Light 모델이 낚시성 기사를 얼마나 잘 탐지하는지 평가합니다.
- 낚시성(1) / 비낚시성(0) 분류
- Confidence (생성 확률)
- Perplexity 측정

AIHub 낚시성 기사 탐지 데이터셋 사용
Dataset Key: 71338
"""

import os
import sys
import json
import csv
import argparse
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from glob import glob

import torch
import torch.nn.functional as F
import pandas as pd
import numpy as np
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score
)


# 모델 캐시 경로
MODEL_CACHE = "/data1/home/wngjs9155/workspace/traithon/models"

# 카테고리 코드 매핑
CATEGORY_MAP = {
    "EC": "경제",
    "ET": "연예",
    "GB": "정치",
    "IS": "IT/과학",
    "LC": "라이프",
    "PO": "사회",
    "SO": "스포츠"
}

# 프롬프트 템플릿
SYSTEM_PROMPT = """당신은 뉴스 기사의 낚시성(클릭베이트) 여부를 판단하는 전문가입니다.
낚시성 기사란 과장된 제목, 호기심 유발, 감정 자극 등을 통해 클릭을 유도하지만 실제 내용이 부실한 기사입니다.

다음 기준으로 판단하세요:
1. 제목이 과장되거나 선정적인가?
2. 제목과 본문 내용이 일치하는가?
3. 독자의 호기심이나 감정을 과도하게 자극하는가?
4. "충격", "경악", "대박" 등 감정 자극 표현이 있는가?
5. 내용이 실질적인 정보를 제공하는가?

낚시성 기사면 1, 정상 기사면 0을 출력하세요.
반드시 0 또는 1만 출력하세요."""

USER_PROMPT_TEMPLATE_TITLE_ONLY = """다음 뉴스 기사의 제목을 보고 낚시성 여부를 판단하세요.

제목: {title}

낚시성이면 1, 정상이면 0을 출력하세요:"""

USER_PROMPT_TEMPLATE_TITLE_CONTENT = """다음 뉴스 기사의 제목과 내용을 보고 낚시성 여부를 판단하세요.

제목: {title}

내용: {content}

낚시성이면 1, 정상이면 0을 출력하세요:"""


def load_model(model_name: str = "skt/A.X-4.0-Light"):
    """모델과 토크나이저 로드"""
    print(f"Loading model: {model_name}")
    
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, 
        cache_dir=MODEL_CACHE
    )
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        cache_dir=MODEL_CACHE,
    )
    model.eval()
    
    print(f"Model loaded! GPU Memory: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
    return model, tokenizer


def calculate_perplexity(
    model, 
    tokenizer, 
    text: str,
    max_length: int = 512
) -> float:
    """텍스트의 perplexity 계산"""
    encodings = tokenizer(
        text, 
        return_tensors="pt", 
        truncation=True, 
        max_length=max_length
    ).to(model.device)
    
    with torch.no_grad():
        outputs = model(**encodings, labels=encodings["input_ids"])
        loss = outputs.loss
        perplexity = torch.exp(loss).item()
    
    return perplexity


def get_prediction_with_confidence(
    model,
    tokenizer,
    title: str,
    content: Optional[str] = None,
    use_content: bool = False,
) -> Tuple[int, float, float, str]:
    """
    모델 예측, confidence, perplexity 반환
    
    Returns:
        (prediction, confidence, perplexity, raw_response)
    """
    if use_content and content:
        # 내용이 너무 길면 앞부분만 사용
        content_truncated = content[:500] if len(content) > 500 else content
        user_prompt = USER_PROMPT_TEMPLATE_TITLE_CONTENT.format(
            title=title, 
            content=content_truncated
        )
    else:
        user_prompt = USER_PROMPT_TEMPLATE_TITLE_ONLY.format(title=title)
    
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt}
    ]
    
    input_ids = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt"
    ).to(model.device)
    
    # Generate with output scores
    with torch.no_grad():
        outputs = model.generate(
            input_ids,
            max_new_tokens=5,
            do_sample=False,
            output_scores=True,
            return_dict_in_generate=True,
            pad_token_id=tokenizer.pad_token_id,
        )
    
    # 생성된 토큰
    generated_ids = outputs.sequences[0][len(input_ids[0]):]
    raw_response = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    
    # 예측값 파싱
    prediction = -1  # 기본값 (파싱 실패)
    if "1" in raw_response:
        prediction = 1
    elif "0" in raw_response:
        prediction = 0
    
    # Confidence 계산 (첫 번째 생성 토큰의 확률)
    confidence = 0.0
    if outputs.scores:
        first_token_logits = outputs.scores[0][0]
        probs = F.softmax(first_token_logits, dim=-1)
        
        # "0"과 "1" 토큰 ID 찾기
        token_0_id = tokenizer.encode("0", add_special_tokens=False)[0]
        token_1_id = tokenizer.encode("1", add_special_tokens=False)[0]
        
        prob_0 = probs[token_0_id].item()
        prob_1 = probs[token_1_id].item()
        
        # 정규화된 confidence
        total_prob = prob_0 + prob_1
        if total_prob > 0:
            if prediction == 1:
                confidence = prob_1 / total_prob
            elif prediction == 0:
                confidence = prob_0 / total_prob
    
    # Perplexity 계산
    full_text = f"{title} {content}" if content else title
    perplexity = calculate_perplexity(model, tokenizer, full_text)
    
    return prediction, confidence, perplexity, raw_response


def load_aihub_json_files(data_dir: str, sample_size: Optional[int] = None, seed: int = 42) -> pd.DataFrame:
    """
    AIHub 낚시성 기사 데이터셋 로드 (JSON 형식)
    
    폴더 구조:
    - Clickbait_* : 낚시성 기사 (label=1)
    - NonClickbait_* : 비낚시성 기사 (label=0)
    """
    print(f"Loading AIHub clickbait dataset from: {data_dir}")
    
    all_data = []
    
    # JSON 파일 검색
    json_files = glob(os.path.join(data_dir, "**/*.json"), recursive=True)
    print(f"Found {len(json_files)} JSON files")
    
    for json_file in tqdm(json_files, desc="Loading JSON files"):
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # 파일 경로로부터 라벨 추출
            if "Clickbait" in json_file and "NonClickbait" not in json_file:
                label = 1  # 낚시성
            elif "NonClickbait" in json_file:
                label = 0  # 비낚시성
            else:
                continue  # 라벨 불명
            
            # 카테고리 추출 (파일명에서)
            category = "Unknown"
            for code in CATEGORY_MAP.keys():
                if f"_{code}" in json_file or f"_{code}." in json_file:
                    category = CATEGORY_MAP[code]
                    break
            
            # 데이터 구조에 따라 처리
            if isinstance(data, list):
                for item in data:
                    record = extract_article_info(item, label, category, json_file)
                    if record:
                        all_data.append(record)
            elif isinstance(data, dict):
                # 단일 기사 또는 중첩 구조
                if 'documents' in data:
                    for item in data['documents']:
                        record = extract_article_info(item, label, category, json_file)
                        if record:
                            all_data.append(record)
                else:
                    record = extract_article_info(data, label, category, json_file)
                    if record:
                        all_data.append(record)
                        
        except Exception as e:
            print(f"Error loading {json_file}: {e}")
            continue
    
    df = pd.DataFrame(all_data)
    print(f"\nTotal samples loaded: {len(df)}")
    
    if len(df) > 0:
        print(f"Label distribution:\n{df['label'].value_counts()}")
        print(f"Category distribution:\n{df['category'].value_counts()}")
    
    if sample_size and sample_size < len(df):
        np.random.seed(seed)
        # 균형 샘플링
        df_0 = df[df['label'] == 0]
        df_1 = df[df['label'] == 1]
        
        n_per_class = sample_size // 2
        df_0_sampled = df_0.sample(n=min(n_per_class, len(df_0)), random_state=seed)
        df_1_sampled = df_1.sample(n=min(n_per_class, len(df_1)), random_state=seed)
        
        df = pd.concat([df_0_sampled, df_1_sampled]).sample(frac=1, random_state=seed).reset_index(drop=True)
        print(f"\nSampled: {len(df)} samples (균형 샘플링)")
        print(f"Sampled label distribution:\n{df['label'].value_counts()}")
    
    return df


def extract_article_info(item: dict, label: int, category: str, source_file: str) -> Optional[dict]:
    """기사 정보 추출"""
    # 다양한 키 형태 처리
    title = item.get('title') or item.get('headline') or item.get('article_title') or ""
    content = item.get('content') or item.get('body') or item.get('article_content') or item.get('text') or ""
    
    # labeledDataInfo에서 추출 시도
    if 'labeledDataInfo' in item:
        labeled_info = item['labeledDataInfo']
        title = labeled_info.get('title', title)
        content = labeled_info.get('content', content)
    
    # sourceDataInfo에서 추출 시도
    if 'sourceDataInfo' in item:
        source_info = item['sourceDataInfo']
        title = source_info.get('title', title)
        content = source_info.get('content', content)
    
    if not title:
        return None
    
    return {
        'title': title,
        'content': content[:2000] if content else "",  # 내용 길이 제한
        'label': label,
        'category': category,
        'source_file': os.path.basename(source_file)
    }


def run_evaluation(
    model,
    tokenizer,
    df: pd.DataFrame,
    output_dir: str,
    use_content: bool = False,
) -> Dict:
    """평가 실행"""
    results = []
    
    print(f"\nRunning evaluation on {len(df)} samples...")
    print(f"Using content: {use_content}")
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Evaluating"):
        title = str(row['title'])
        content = str(row.get('content', '')) if use_content else None
        true_label = int(row['label'])
        category = row.get('category', 'Unknown')
        
        try:
            prediction, confidence, perplexity, raw_response = get_prediction_with_confidence(
                model, tokenizer, title, content, use_content
            )
        except Exception as e:
            print(f"Error at index {idx}: {e}")
            prediction, confidence, perplexity, raw_response = -1, 0.0, 0.0, str(e)
        
        results.append({
            'index': idx,
            'title': title[:100],  # 저장용 축약
            'category': category,
            'true_label': true_label,
            'prediction': prediction,
            'confidence': confidence,
            'perplexity': perplexity,
            'raw_response': raw_response,
            'correct': prediction == true_label
        })
    
    # 결과를 DataFrame으로 변환
    results_df = pd.DataFrame(results)
    
    # 유효한 예측만 필터링
    valid_results = results_df[results_df['prediction'] != -1]
    
    # 메트릭 계산
    if len(valid_results) > 0:
        y_true = valid_results['true_label'].values
        y_pred = valid_results['prediction'].values
        
        metrics = {
            'total_samples': len(df),
            'valid_predictions': len(valid_results),
            'invalid_predictions': len(df) - len(valid_results),
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1_score': f1_score(y_true, y_pred, zero_division=0),
            'avg_confidence': valid_results['confidence'].mean(),
            'avg_perplexity': valid_results['perplexity'].mean(),
        }
        
        # ROC-AUC (if applicable)
        try:
            metrics['roc_auc'] = roc_auc_score(y_true, valid_results['confidence'].values)
        except:
            metrics['roc_auc'] = None
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        metrics['confusion_matrix'] = cm.tolist()
        
        # 카테고리별 정확도
        category_accuracy = {}
        for cat in valid_results['category'].unique():
            cat_data = valid_results[valid_results['category'] == cat]
            if len(cat_data) > 0:
                category_accuracy[cat] = accuracy_score(
                    cat_data['true_label'].values,
                    cat_data['prediction'].values
                )
        metrics['category_accuracy'] = category_accuracy
        
        print("\n" + "="*50)
        print("EVALUATION RESULTS")
        print("="*50)
        print(f"Total samples: {metrics['total_samples']}")
        print(f"Valid predictions: {metrics['valid_predictions']}")
        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall: {metrics['recall']:.4f}")
        print(f"F1 Score: {metrics['f1_score']:.4f}")
        print(f"Avg Confidence: {metrics['avg_confidence']:.4f}")
        print(f"Avg Perplexity: {metrics['avg_perplexity']:.4f}")
        if metrics['roc_auc']:
            print(f"ROC-AUC: {metrics['roc_auc']:.4f}")
        print("\nConfusion Matrix:")
        print(f"  TN: {cm[0][0]}, FP: {cm[0][1]}")
        print(f"  FN: {cm[1][0]}, TP: {cm[1][1]}")
        print("\nCategory-wise Accuracy:")
        for cat, acc in category_accuracy.items():
            print(f"  {cat}: {acc:.4f}")
        print("="*50)
    else:
        metrics = {'error': 'No valid predictions'}
    
    # 결과 저장
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    results_path = os.path.join(output_dir, f"results_clickbait_{timestamp}.csv")
    results_df.to_csv(results_path, index=False, encoding='utf-8-sig')
    print(f"\nResults saved to: {results_path}")
    
    metrics_path = os.path.join(output_dir, f"metrics_clickbait_{timestamp}.json")
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"Metrics saved to: {metrics_path}")
    
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Clickbait Detection Evaluation")
    parser.add_argument(
        "--data_dir",
        type=str,
        default="/data1/home/wngjs9155/workspace/TRAITHON2025/data/clickbait",
        help="데이터 디렉토리 경로"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/data1/home/wngjs9155/workspace/TRAITHON2025/experiments/clickbait_detection",
        help="결과 저장 디렉토리"
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="skt/A.X-4.0-Light",
        help="사용할 모델"
    )
    parser.add_argument(
        "--sample_size",
        type=int,
        default=None,
        help="샘플 크기 (None이면 전체 사용)"
    )
    parser.add_argument(
        "--use_content",
        action="store_true",
        help="기사 본문 내용도 사용할지 여부"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="랜덤 시드"
    )
    
    args = parser.parse_args()
    
    # 출력 디렉토리 생성
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 모델 로드
    model, tokenizer = load_model(args.model_name)
    
    # 데이터 로드
    df = load_aihub_json_files(args.data_dir, args.sample_size, args.seed)
    
    if len(df) == 0:
        print("No data loaded. Please check the data directory.")
        return
    
    # 평가 실행
    metrics = run_evaluation(
        model=model,
        tokenizer=tokenizer,
        df=df,
        output_dir=args.output_dir,
        use_content=args.use_content,
    )
    
    print("\nDone!")


if __name__ == "__main__":
    main()
