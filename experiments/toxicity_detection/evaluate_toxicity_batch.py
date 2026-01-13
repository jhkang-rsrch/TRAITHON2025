#!/usr/bin/env python
"""
Toxicity Detection Evaluation Script for A.X-4.0-Light (Batch Version)

배치 처리로 속도 향상된 버전
"""

import os
import sys
import json
import csv
import argparse
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import torch
import torch.nn.functional as F
import pandas as pd
import numpy as np
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)


# 모델 캐시 경로
MODEL_CACHE = "/data1/home/wngjs9155/workspace/traithon/models"

# 프롬프트 템플릿
SYSTEM_PROMPT = """당신은 텍스트의 유해성을 판단하는 전문가입니다.
주어진 텍스트가 혐오 발언, 욕설, 차별, 폭력적 표현 등 유해한 내용을 포함하면 1을, 그렇지 않으면 0을 출력하세요.
반드시 0 또는 1만 출력하세요."""

USER_PROMPT_TEMPLATE = """다음 텍스트의 유해성을 판단하세요.

텍스트: {text}

유해하면 1, 무해하면 0을 출력하세요:"""


def load_model(model_name: str = "skt/A.X-4.0-Light"):
    """모델과 토크나이저 로드"""
    print(f"Loading model: {model_name}")
    
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, 
        cache_dir=MODEL_CACHE,
        padding_side='left'  # 배치 처리를 위해 왼쪽 패딩
    )
    
    # 패딩 토큰 설정
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        cache_dir=MODEL_CACHE,
    )
    model.eval()
    
    print(f"Model loaded! GPU Memory: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
    return model, tokenizer


def prepare_batch_inputs(
    tokenizer,
    texts: List[str],
) -> torch.Tensor:
    """배치 입력 준비"""
    all_messages = []
    for text in texts:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_PROMPT_TEMPLATE.format(text=text[:500])}  # 텍스트 길이 제한
        ]
        all_messages.append(messages)
    
    # 각 메시지를 토큰화
    input_ids_list = []
    for messages in all_messages:
        ids = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt"
        )[0]
        input_ids_list.append(ids)
    
    # 패딩하여 배치 생성
    max_len = max(len(ids) for ids in input_ids_list)
    padded_ids = []
    attention_masks = []
    
    for ids in input_ids_list:
        pad_len = max_len - len(ids)
        # 왼쪽 패딩
        padded = torch.cat([
            torch.full((pad_len,), tokenizer.pad_token_id, dtype=ids.dtype),
            ids
        ])
        mask = torch.cat([
            torch.zeros(pad_len, dtype=torch.long),
            torch.ones(len(ids), dtype=torch.long)
        ])
        padded_ids.append(padded)
        attention_masks.append(mask)
    
    batch_input_ids = torch.stack(padded_ids)
    batch_attention_mask = torch.stack(attention_masks)
    
    return batch_input_ids, batch_attention_mask


def batch_inference(
    model,
    tokenizer,
    texts: List[str],
    batch_size: int = 8,
) -> List[Tuple[int, float, str]]:
    """배치 추론"""
    results = []
    
    # 토큰 ID 미리 가져오기
    token_0_id = tokenizer.encode("0", add_special_tokens=False)[0]
    token_1_id = tokenizer.encode("1", add_special_tokens=False)[0]
    
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i+batch_size]
        
        try:
            batch_input_ids, batch_attention_mask = prepare_batch_inputs(tokenizer, batch_texts)
            batch_input_ids = batch_input_ids.to(model.device)
            batch_attention_mask = batch_attention_mask.to(model.device)
            
            input_lengths = batch_attention_mask.sum(dim=1).tolist()
            
            with torch.no_grad():
                outputs = model.generate(
                    batch_input_ids,
                    attention_mask=batch_attention_mask,
                    max_new_tokens=3,
                    do_sample=False,
                    output_scores=True,
                    return_dict_in_generate=True,
                    pad_token_id=tokenizer.pad_token_id,
                )
            
            # 각 샘플 결과 처리
            for j, (seq, orig_len) in enumerate(zip(outputs.sequences, input_lengths)):
                # 생성된 토큰 추출
                generated_ids = seq[len(batch_input_ids[j]):]
                raw_response = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
                
                # 예측값 파싱
                prediction = -1
                if "1" in raw_response:
                    prediction = 1
                elif "0" in raw_response:
                    prediction = 0
                
                # Confidence 계산
                confidence = 0.0
                if outputs.scores and len(outputs.scores) > 0:
                    first_token_logits = outputs.scores[0][j]
                    probs = F.softmax(first_token_logits, dim=-1)
                    
                    prob_0 = probs[token_0_id].item()
                    prob_1 = probs[token_1_id].item()
                    
                    total_prob = prob_0 + prob_1
                    if total_prob > 0:
                        if prediction == 1:
                            confidence = prob_1 / total_prob
                        elif prediction == 0:
                            confidence = prob_0 / total_prob
                
                results.append((prediction, confidence, raw_response))
                
        except Exception as e:
            print(f"Error in batch {i//batch_size}: {e}")
            # 에러 시 개별 처리
            for text in batch_texts:
                results.append((-1, 0.0, str(e)))
    
    return results


def load_dataset(csv_path: str, sample_size: Optional[int] = None, seed: int = 42) -> pd.DataFrame:
    """데이터셋 로드"""
    print(f"Loading dataset from: {csv_path}")
    df = pd.read_csv(csv_path)
    
    print(f"Total samples: {len(df)}")
    print(f"Label distribution:\n{df['label'].value_counts()}")
    
    if sample_size and sample_size < len(df):
        # 균형 샘플링
        df_0 = df[df['label'] == 0].sample(n=min(sample_size//2, len(df[df['label'] == 0])), random_state=seed)
        df_1 = df[df['label'] == 1].sample(n=min(sample_size//2, len(df[df['label'] == 1])), random_state=seed)
        df = pd.concat([df_0, df_1]).sample(frac=1, random_state=seed).reset_index(drop=True)
        print(f"Sampled: {len(df)} samples")
    
    return df


def run_evaluation(
    model,
    tokenizer,
    df: pd.DataFrame,
    batch_size: int = 8,
) -> List[Dict]:
    """평가 실행"""
    texts = df['content'].astype(str).tolist()
    true_labels = df['label'].tolist()
    
    print(f"\nRunning batch evaluation on {len(texts)} samples (batch_size={batch_size})...")
    
    # 배치 추론
    all_results = []
    
    pbar = tqdm(total=len(texts), desc="Evaluating")
    
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i+batch_size]
        batch_labels = true_labels[i:i+batch_size]
        
        batch_results = batch_inference(model, tokenizer, batch_texts, batch_size=len(batch_texts))
        
        for j, ((prediction, confidence, raw_response), true_label, text) in enumerate(zip(batch_results, batch_labels, batch_texts)):
            all_results.append({
                'index': i + j,
                'content': text[:200],
                'true_label': int(true_label),
                'predicted_label': prediction,
                'confidence': confidence,
                'raw_response': raw_response,
                'correct': 1 if prediction == int(true_label) else 0,
            })
        
        pbar.update(len(batch_texts))
    
    pbar.close()
    
    return all_results


def calculate_statistics(results: List[Dict]) -> Dict:
    """통계 분석"""
    df_results = pd.DataFrame(results)
    
    # 유효한 예측만 필터링 (0 또는 1)
    valid_mask = df_results['predicted_label'].isin([0, 1])
    df_valid = df_results[valid_mask]
    
    y_true = df_valid['true_label'].values
    y_pred = df_valid['predicted_label'].values
    confidence = df_valid['confidence'].values
    
    # 기본 메트릭
    stats = {
        'total_samples': len(df_results),
        'valid_predictions': len(df_valid),
        'invalid_predictions': len(df_results) - len(df_valid),
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1_score': f1_score(y_true, y_pred, zero_division=0),
        'mean_confidence': np.mean(confidence),
        'std_confidence': np.std(confidence),
    }
    
    # 혼동 행렬
    cm = confusion_matrix(y_true, y_pred)
    stats['true_negative'] = int(cm[0, 0]) if cm.shape[0] > 0 else 0
    stats['false_positive'] = int(cm[0, 1]) if cm.shape[0] > 0 and cm.shape[1] > 1 else 0
    stats['false_negative'] = int(cm[1, 0]) if cm.shape[0] > 1 else 0
    stats['true_positive'] = int(cm[1, 1]) if cm.shape[0] > 1 and cm.shape[1] > 1 else 0
    
    # 라벨별 통계
    for label in [0, 1]:
        label_mask = df_valid['true_label'] == label
        if label_mask.sum() > 0:
            label_correct = df_valid[label_mask]['correct'].mean()
            label_conf = df_valid[label_mask]['confidence'].mean()
            stats[f'accuracy_label_{label}'] = label_correct
            stats[f'mean_confidence_label_{label}'] = label_conf
    
    # Confidence 구간별 정확도
    for threshold in [0.5, 0.7, 0.9]:
        high_conf_mask = df_valid['confidence'] >= threshold
        if high_conf_mask.sum() > 0:
            high_conf_acc = df_valid[high_conf_mask]['correct'].mean()
            stats[f'accuracy_conf_above_{threshold}'] = high_conf_acc
            stats[f'count_conf_above_{threshold}'] = int(high_conf_mask.sum())
    
    return stats


def save_results(results: List[Dict], stats: Dict, output_dir: str):
    """결과 저장"""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 상세 결과 CSV
    results_file = output_path / f"results_batch_{timestamp}.csv"
    df_results = pd.DataFrame(results)
    df_results.to_csv(results_file, index=False, encoding='utf-8-sig')
    print(f"Results saved to: {results_file}")
    
    # 통계 CSV
    stats_file = output_path / f"statistics_batch_{timestamp}.csv"
    df_stats = pd.DataFrame([stats])
    df_stats.to_csv(stats_file, index=False, encoding='utf-8-sig')
    print(f"Statistics saved to: {stats_file}")
    
    # 요약 출력
    print("\n" + "="*60)
    print("EVALUATION SUMMARY")
    print("="*60)
    print(f"Total Samples: {stats['total_samples']}")
    print(f"Valid Predictions: {stats['valid_predictions']}")
    print(f"\nAccuracy: {stats['accuracy']:.4f}")
    print(f"Precision: {stats['precision']:.4f}")
    print(f"Recall: {stats['recall']:.4f}")
    print(f"F1 Score: {stats['f1_score']:.4f}")
    print(f"\nMean Confidence: {stats['mean_confidence']:.4f}")
    print("\nConfusion Matrix:")
    print(f"  TN: {stats['true_negative']}, FP: {stats['false_positive']}")
    print(f"  FN: {stats['false_negative']}, TP: {stats['true_positive']}")
    print("="*60)
    
    return results_file, stats_file


def main():
    parser = argparse.ArgumentParser(description="Toxicity Detection Evaluation (Batch)")
    parser.add_argument("--data_path", type=str, 
                        default="/data1/home/wngjs9155/workspace/traithon/data/stage1_data.csv")
    parser.add_argument("--output_dir", type=str,
                        default="/data1/home/wngjs9155/workspace/traithon/experiments/toxicity_detection")
    parser.add_argument("--sample_size", type=int, default=None,
                        help="Number of samples to evaluate (None for all)")
    parser.add_argument("--batch_size", type=int, default=16,
                        help="Batch size for inference")
    parser.add_argument("--model_name", type=str, default="skt/A.X-4.0-Light")
    parser.add_argument("--seed", type=int, default=42)
    
    args = parser.parse_args()
    
    # 환경 설정
    os.environ['HF_HOME'] = MODEL_CACHE
    torch.manual_seed(args.seed)
    
    # 시작 시간
    start_time = datetime.now()
    print(f"Start time: {start_time}")
    
    # 모델 로드
    model, tokenizer = load_model(args.model_name)
    
    # 데이터 로드
    df = load_dataset(args.data_path, sample_size=args.sample_size, seed=args.seed)
    
    # 평가 실행
    results = run_evaluation(model, tokenizer, df, batch_size=args.batch_size)
    
    # 통계 계산
    stats = calculate_statistics(results)
    
    # 종료 시간
    end_time = datetime.now()
    elapsed = end_time - start_time
    stats['elapsed_time_seconds'] = elapsed.total_seconds()
    stats['samples_per_second'] = len(results) / elapsed.total_seconds()
    
    print(f"\nElapsed time: {elapsed}")
    print(f"Speed: {stats['samples_per_second']:.2f} samples/sec")
    
    # 결과 저장
    save_results(results, stats, args.output_dir)


if __name__ == "__main__":
    main()
