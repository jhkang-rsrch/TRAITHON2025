#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
낚시성 기사 데이터에서 날짜를 추출하여 서브 데이터셋 생성
"""

import os
import json
import re
from datetime import datetime
from collections import defaultdict

import pandas as pd


def extract_date_from_content(content):
    """
    기사 본문에서 날짜를 추출합니다.
    
    패턴:
    1. YYYY년 MM월 DD일 형식
    2. YYYY.MM.DD, YYYY/MM/DD, YYYY-MM-DD 형식
    """
    if not content:
        return None
    
    # 패턴 1: 2024년 1월 15일 형식
    pattern1 = r'(20[12]\d)년\s*(\d{1,2})월\s*(\d{1,2})일'
    match1 = re.search(pattern1, content)
    if match1:
        year, month, day = match1.groups()
        try:
            date = datetime(int(year), int(month), int(day))
            return date.strftime('%Y-%m-%d')
        except ValueError:
            pass
    
    # 패턴 2: 2024.01.15, 2024/01/15, 2024-01-15 형식
    pattern2 = r'(20[12]\d)[\.\/\-](\d{1,2})[\.\/\-](\d{1,2})'
    match2 = re.search(pattern2, content)
    if match2:
        year, month, day = match2.groups()
        try:
            date = datetime(int(year), int(month), int(day))
            return date.strftime('%Y-%m-%d')
        except ValueError:
            pass
    
    return None


def process_json_file(filepath, split_name):
    """
    단일 JSON 파일을 처리하여 날짜가 있는 기사 정보를 추출합니다.
    """
    results = []
    
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        print(f"  [오류] 파일 읽기 실패: {filepath} - {e}")
        return results
    
    source_info = data.get('sourceDataInfo', {})
    label_info = data.get('labeledDataInfo', {})
    
    news_id = source_info.get('newsID', '')
    title = source_info.get('newsTitle', '')
    content = source_info.get('newsContent', '')
    category = source_info.get('newsCategory', '')
    subcategory = source_info.get('newsSubcategory', '')
    clickbait_label = label_info.get('clickbaitClass', -1)
    
    # 날짜 추출
    extracted_date = extract_date_from_content(content)
    
    if extracted_date:
        results.append({
            'news_id': news_id,
            'title': title,
            'content': content,
            'category': category,
            'subcategory': subcategory,
            'extracted_date': extracted_date,
            'clickbait_label': clickbait_label,
            'split': split_name,
            'source_file': os.path.basename(filepath)
        })
    
    return results


def main():
    base_path = '/data1/home/wngjs9155/workspace/TRAITHON2025/data/clickbait/146.낚시성_기사_탐지_데이터/01-1.정식개방데이터'
    output_dir = '/data1/home/wngjs9155/workspace/TRAITHON2025/data/clickbait_with_date'
    
    os.makedirs(output_dir, exist_ok=True)
    
    all_results = []
    stats = defaultdict(int)
    
    # Training과 Validation 데이터 처리
    splits = [
        ('Training', 'Training'),
        ('Validation', 'Validation')
    ]
    
    for split_name, split_folder in splits:
        split_path = os.path.join(base_path, split_folder)
        
        if not os.path.exists(split_path):
            print(f"[경고] 경로가 존재하지 않습니다: {split_path}")
            continue
        
        print(f"\n{'='*60}")
        print(f"[{split_name}] 데이터 처리 중...")
        print(f"{'='*60}")
        
        file_count = 0
        found_count = 0
        
        # 재귀적으로 모든 JSON 파일 탐색
        for root, dirs, files in os.walk(split_path):
            json_files = [f for f in files if f.endswith('.json')]
            
            for json_file in json_files:
                filepath = os.path.join(root, json_file)
                file_count += 1
                
                results = process_json_file(filepath, split_name)
                if results:
                    all_results.extend(results)
                    found_count += len(results)
                
                if file_count % 50000 == 0:
                    print(f"  처리 중: {file_count:,}개 파일, 날짜 추출: {found_count:,}개")
        
        stats[f'{split_name}_total'] = file_count
        stats[f'{split_name}_with_date'] = found_count
        
        print(f"\n[{split_name}] 완료:")
        print(f"  - 전체 파일: {file_count:,}개")
        print(f"  - 날짜 추출: {found_count:,}개 ({found_count/file_count*100:.2f}%)")
    
    # 결과 저장
    print(f"\n{'='*60}")
    print("결과 저장 중...")
    print(f"{'='*60}")
    
    if all_results:
        df = pd.DataFrame(all_results)
        
        # CSV 저장
        csv_path = os.path.join(output_dir, 'clickbait_with_date.csv')
        df.to_csv(csv_path, index=False, encoding='utf-8-sig')
        print(f"CSV 저장 완료: {csv_path}")
        
        # JSON 저장
        json_path = os.path.join(output_dir, 'clickbait_with_date.json')
        df.to_json(json_path, orient='records', force_ascii=False, indent=2)
        print(f"JSON 저장 완료: {json_path}")
        
        # 통계 출력
        print(f"\n{'='*60}")
        print("최종 통계")
        print(f"{'='*60}")
        print(f"전체 추출 기사 수: {len(df):,}개")
        print(f"\n분할별 통계:")
        for split in df['split'].unique():
            split_df = df[df['split'] == split]
            print(f"  {split}: {len(split_df):,}개")
            print(f"    - Clickbait: {len(split_df[split_df['clickbait_label'] == 1]):,}개")
            print(f"    - Non-clickbait: {len(split_df[split_df['clickbait_label'] == 0]):,}개")
        
        print(f"\n날짜 범위:")
        dates = pd.to_datetime(df['extracted_date'])
        print(f"  - 최소: {dates.min().strftime('%Y-%m-%d')}")
        print(f"  - 최대: {dates.max().strftime('%Y-%m-%d')}")
        
        print(f"\n카테고리별 통계:")
        for cat in sorted(df['category'].unique()):
            cat_count = len(df[df['category'] == cat])
            print(f"  {cat}: {cat_count:,}개")
    else:
        print("추출된 데이터가 없습니다.")
    
    print(f"\n완료!")


if __name__ == '__main__':
    main()
