#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
속보성 기사 유형별 분석
- 재난, 속보, 공익정보, 감염병/바이러스 등
"""

import os
import json
import re
import pandas as pd
from collections import defaultdict, Counter
from glob import glob

def load_all_data(data_dir):
    """전체 데이터 로드"""
    all_data = []
    
    # Training과 Validation 데이터 모두 로드
    for split in ['Training', 'Validation']:
        label_dir = os.path.join(data_dir, split, '02.라벨링데이터')
        if not os.path.exists(label_dir):
            print(f"  경로 없음: {label_dir}")
            continue
        
        json_files = glob(os.path.join(label_dir, '*.json'))
        print(f"  {split}: {len(json_files):,}개 파일 발견")
        
        for json_file in json_files:
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                # sourceDataInfo와 labeledDataInfo 추출
                source_info = data.get('sourceDataInfo', {})
                labeling_info = data.get('labeledDataInfo', {})
                
                article = {
                    'news_id': source_info.get('newsID', ''),
                    'category': source_info.get('newsCategory', ''),
                    'subcategory': source_info.get('newsSubcategory', ''),
                    'title': source_info.get('newsTitle', ''),
                    'subtitle': source_info.get('newsSubTitle', ''),
                    'content': source_info.get('newsContent', ''),
                    'clickbait_label': labeling_info.get('clickbaitClass', 0),
                    'split': split
                }
                
                all_data.append(article)
                
            except Exception as e:
                continue
    
    return all_data


def classify_breaking_news(title, content):
    """속보성 기사 유형 분류"""
    text = f"{title} {content}".lower() if content else title.lower()
    
    categories = {
        '재난/사고': {
            'keywords': [
                '지진', '태풍', '홍수', '폭우', '폭설', '산불', '화재', '붕괴', '폭발',
                '침몰', '추락', '전복', '탈선', '충돌', '참사', '재난', '재해',
                '대피', '구조', '실종', '사망자', '부상자', '인명피해', '이재민',
                '쓰나미', '해일', '가뭄', '폭염', '한파', '산사태', '토사', '낙뢰'
            ]
        },
        '속보/긴급': {
            'keywords': [
                '속보', '긴급', '단독', '특보', '돌발', '급보', '속전속결',
                '방금', '지금', '현재', '실시간', '생중계', '현장',
                '1보', '2보', '3보', '종합', '상보'
            ]
        },
        '감염병/바이러스': {
            'keywords': [
                '코로나', '코로나19', 'covid', '확진', '감염', '바이러스', '전염병', '감염병',
                '메르스', 'mers', '사스', 'sars', '신종플루', 'h1n1', '조류독감',
                '에볼라', '지카', '콜레라', '장티푸스', '결핵', '홍역', '독감', '인플루엔자',
                '격리', '방역', '백신', '접종', '음성', '양성',
                '확산', '팬데믹', '대유행', '발병', '집단감염', '역학조사', '자가격리',
                '사회적거리두기', '마스크', '손소독', '비말', '밀접접촉'
            ]
        },
        '공익정보/정부발표': {
            'keywords': [
                '정부발표', '청와대', '대통령', '총리', '장관', '정부', '국무회의',
                '정책', '시행', '발효', '공포', '발표', '공지', '안내', '알림',
                '주의보', '경보', '특보', '행정명령', '긴급명령', '대책본부',
                '기상청', '질병관리', '식약처', '국토부', '환경부', '복지부',
                '국민 여러분', '국민께', '당부', '요청', '협조'
            ]
        },
        '범죄/사건': {
            'keywords': [
                '살인', '폭행', '납치', '유괴', '강도', '절도', '사기', '횡령', '배임',
                '성폭력', '성범죄', '아동학대', '가정폭력', '스토킹', '협박', '공갈',
                '구속', '체포', '수사', '기소', '재판', '판결', '선고', '무죄', '유죄',
                '피의자', '용의자', '범인', '검거', '자수', '도주', '수배',
                '마약', '음주운전', '뺑소니', '교통사고'
            ]
        },
        '경제/금융 속보': {
            'keywords': [
                '증시', '주가', '폭락', '폭등', '급락', '급등', '코스피', '코스닥',
                '환율', '금리', '인상', '인하', '물가', '인플레이션', '디플레이션',
                '기준금리', '한국은행', '연준', 'fed', '금융위기', '경제위기',
                '부도', '파산', '청산', '회생', '구조조정', '대량해고',
                '유가', '국제유가', '원유', '가스'
            ]
        },
        '외교/안보': {
            'keywords': [
                '북한', '김정은', '미사일', '핵실험', '도발', '발사', '위협',
                '전쟁', '군사', '국방', '안보', '휴전', '평화', '회담', '정상회담',
                '테러', '폭탄', '알카에다', '탈레반',
                '외교', '영토', '분쟁', '제재', '협상', '합의'
            ]
        }
    }
    
    matched_categories = []
    
    for category, info in categories.items():
        for keyword in info['keywords']:
            if keyword in text:
                matched_categories.append(category)
                break
    
    return matched_categories if matched_categories else ['일반 기사']


def main():
    data_dir = '/data1/home/wngjs9155/workspace/TRAITHON2025/data/clickbait/146.낚시성_기사_탐지_데이터/01-1.정식개방데이터'
    output_dir = '/data1/home/wngjs9155/workspace/TRAITHON2025/experiments/clickbait_detection'
    
    print("전체 데이터 로드 중...")
    all_data = load_all_data(data_dir)
    print(f"\n전체 데이터: {len(all_data):,}개")
    
    if len(all_data) == 0:
        print("데이터를 찾을 수 없습니다!")
        return
    
    # 분류 수행
    print("\n속보성 기사 분류 중...")
    
    category_counts = defaultdict(int)
    category_by_clickbait = defaultdict(lambda: {'clickbait': 0, 'non_clickbait': 0})
    category_examples = defaultdict(list)
    
    for idx, article in enumerate(all_data):
        if idx % 50000 == 0:
            print(f"  처리 중: {idx:,}/{len(all_data):,}")
        
        title = article.get('title', '')
        content = article.get('content', '')
        clickbait_label = article.get('clickbait_label', 0)
        
        is_clickbait = clickbait_label == 1
        
        categories = classify_breaking_news(title, content)
        
        for cat in categories:
            category_counts[cat] += 1
            if is_clickbait:
                category_by_clickbait[cat]['clickbait'] += 1
            else:
                category_by_clickbait[cat]['non_clickbait'] += 1
            
            # 예시 저장 (카테고리당 최대 5개)
            if len(category_examples[cat]) < 5:
                category_examples[cat].append({
                    'title': title,
                    'is_clickbait': is_clickbait
                })
    
    # 결과 출력
    print("\n" + "="*80)
    print("속보성 기사 유형별 분석 결과")
    print("="*80)
    
    total = len(all_data)
    
    # 정렬 (일반 기사 제외하고 내림차순)
    sorted_cats = sorted(
        [(k, v) for k, v in category_counts.items() if k != '일반 기사'],
        key=lambda x: x[1],
        reverse=True
    )
    
    print(f"\n전체 기사 수: {total:,}개\n")
    print("-"*80)
    print(f"{'유형':<20} {'기사 수':>12} {'비율':>10} {'낚시성':>10} {'비낚시성':>10} {'낚시성비율':>10}")
    print("-"*80)
    
    breaking_news_total = 0
    
    for cat, count in sorted_cats:
        pct = count / total * 100
        cb = category_by_clickbait[cat]['clickbait']
        non_cb = category_by_clickbait[cat]['non_clickbait']
        cb_ratio = cb / count * 100 if count > 0 else 0
        
        print(f"{cat:<20} {count:>12,} {pct:>9.2f}% {cb:>10,} {non_cb:>10,} {cb_ratio:>9.1f}%")
        breaking_news_total += count
    
    # 일반 기사
    general_count = category_counts.get('일반 기사', 0)
    general_pct = general_count / total * 100 if total > 0 else 0
    cb = category_by_clickbait['일반 기사']['clickbait']
    non_cb = category_by_clickbait['일반 기사']['non_clickbait']
    cb_ratio = cb / general_count * 100 if general_count > 0 else 0
    
    print("-"*80)
    print(f"{'일반 기사':<20} {general_count:>12,} {general_pct:>9.2f}% {cb:>10,} {non_cb:>10,} {cb_ratio:>9.1f}%")
    print("-"*80)
    
    # 속보성 기사 전체 (중복 포함)
    print(f"\n※ 속보성 기사 총 매칭: {breaking_news_total:,}건 (중복 포함, 한 기사가 여러 유형에 속할 수 있음)")
    
    # 카테고리별 예시 출력
    print("\n" + "="*80)
    print("유형별 예시 (제목)")
    print("="*80)
    
    for cat, count in sorted_cats[:7]:  # 상위 7개 카테고리만
        print(f"\n[{cat}] (총 {count:,}건)")
        for ex in category_examples[cat]:
            cb_mark = "[CB]" if ex['is_clickbait'] else "[Non]"
            title = ex['title'][:60] + "..." if len(ex['title']) > 60 else ex['title']
            print(f"  {cb_mark} {title}")
    
    # CSV 저장
    results = []
    for cat, count in sorted_cats + [('일반 기사', general_count)]:
        cb = category_by_clickbait[cat]['clickbait']
        non_cb = category_by_clickbait[cat]['non_clickbait']
        results.append({
            'category': cat,
            'count': count,
            'percentage': round(count / total * 100, 2),
            'clickbait_count': cb,
            'non_clickbait_count': non_cb,
            'clickbait_ratio': round(cb / count * 100, 2) if count > 0 else 0
        })
    
    results_df = pd.DataFrame(results)
    csv_path = os.path.join(output_dir, 'breaking_news_category_stats.csv')
    results_df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"\n\nCSV 저장: {csv_path}")
    
    # 요약 통계
    print("\n" + "="*80)
    print("요약 통계")
    print("="*80)
    
    # 속보성 기사 유형별 분포 (일반 기사 제외)
    breaking_cats = [cat for cat, _ in sorted_cats]
    
    print(f"\n1. 속보성 기사 유형 수: {len(breaking_cats)}개")
    print(f"2. 속보성 기사 매칭 비율: {(total - general_count) / total * 100:.1f}% ({total - general_count:,}건)")
    print(f"3. 일반 기사 비율: {general_pct:.1f}% ({general_count:,}건)")
    
    # 낚시성 비율이 높은 유형
    high_cb_cats = sorted(
        [(cat, category_by_clickbait[cat]['clickbait'] / category_counts[cat] * 100)
         for cat in breaking_cats if category_counts[cat] >= 1000],
        key=lambda x: x[1],
        reverse=True
    )
    
    print(f"\n4. 낚시성 비율이 높은 속보성 유형 (1,000건 이상):")
    for cat, ratio in high_cb_cats[:5]:
        print(f"   - {cat}: {ratio:.1f}%")
    
    print("\n완료!")


if __name__ == '__main__':
    main()
