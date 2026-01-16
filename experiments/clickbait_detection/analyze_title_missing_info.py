#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
60만건 전체 데이터에서 제목의 정보 부족 요소 분석
"""

import os
import json
import re
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor
import multiprocessing

import pandas as pd


# 정보 부족 요소 패턴 정의
MISSING_INFO_PATTERNS = {
    # 1. 주어 생략 (문장 시작이 동사/형용사로 시작하거나 "~가", "~은", "~이" 없는 경우)
    'subject_missing': {
        'description': '주어 생략 (누가?)',
        'patterns': [
            r'^[가-힣]+했다',  # 동사로 시작
            r'^[가-힣]+된다',
            r'^[가-힣]+한다',
            r'^\"',  # 인용으로 시작 (주어 불명확)
            r'^\'',
        ]
    },
    
    # 2. 모호한 지시어/대명사 사용
    'vague_reference': {
        'description': '모호한 지시어 (이것, 그것, 이 사람 등)',
        'patterns': [
            r'이것|그것|저것',
            r'이\s?사람|그\s?사람|저\s?사람',
            r'이\s?남자|그\s?남자|이\s?여자|그\s?여자',
            r'이\s?분|그\s?분',
            r'해당\s',
            r'모\s?씨|김\s?모|이\s?모|박\s?모|최\s?모',
            r'A씨|B씨|C씨',
            r'모\s?사장|모\s?대표|모\s?의원',
        ]
    },
    
    # 3. 클릭 유도 표현 (정보 은닉)
    'clickbait_teaser': {
        'description': '클릭 유도 표현 (정보 은닉)',
        'patterns': [
            r'알고\s?보니',
            r'알\s?고\s?봤더니',
            r'결국',
            r'충격',
            r'경악',
            r'폭로',
            r'논란',
            r'파문',
            r'발칵',
            r'난리',
            r'화제',
            r'실화',
            r'대박',
            r'헉',
            r'헐',
            r'세상에',
            r'믿기\s?힘든',
            r'놀라운',
            r'충격적',
            r'경악할',
            r'어마어마',
        ]
    },
    
    # 4. 생략 부호 사용
    'ellipsis_usage': {
        'description': '생략 부호 사용 (..., ~ 등)',
        'patterns': [
            r'\.{2,}',  # ..., ....
            r'…',
            r'~$',  # 끝에 ~
            r'\?{2,}',  # ??
            r'\!{2,}',  # !!
        ]
    },
    
    # 5. 의문형 제목 (답을 주지 않음)
    'question_without_answer': {
        'description': '의문형 제목 (답 미제공)',
        'patterns': [
            r'\?$',
            r'\?\s*$',
            r'왜\s',
            r'어떻게\s',
            r'무엇|뭐가|뭘',
            r'누가\s',
            r'언제\s',
            r'어디서\s',
            r'~일까',
            r'~할까',
            r'~인가',
        ]
    },
    
    # 6. 불완전한 인용 (따옴표가 닫히지 않음)
    'incomplete_quote': {
        'description': '불완전한 인용 (따옴표 불일치)',
        'patterns': [
            r'^\"[^\"]*$',  # 시작 따옴표만 있음
            r'^\'[^\']*$',
            r'\"[^\"]*$',  # 끝에 따옴표 없음
        ]
    },
    
    # 7. 숫자/결과 은닉
    'hidden_numbers': {
        'description': '숫자/결과 은닉 (N위, 몇 등)',
        'patterns': [
            r'\d+위',
            r'몇\s?(명|개|번|위|원|배)',
            r'몇몇',
            r'일부',
            r'다수',
            r'상당수',
            r'어느\s?정도',
            r'얼마나',
        ]
    },
    
    # 8. 시간 정보 모호
    'vague_time': {
        'description': '시간 정보 모호 (곧, 최근 등)',
        'patterns': [
            r'최근',
            r'곧',
            r'이번',
            r'지난번',
            r'그때',
            r'당시',
            r'오래전',
            r'얼마\s?전',
            r'며칠\s?전',
            r'몇\s?달\s?전',
        ]
    },
    
    # 9. 장소 정보 모호
    'vague_location': {
        'description': '장소 정보 모호 (어디선가, 모처 등)',
        'patterns': [
            r'어디선가',
            r'모처',
            r'어느\s?곳',
            r'그곳',
            r'이곳',
            r'현장',
            r'한\s?지역',
        ]
    },
    
    # 10. 낚시성 수식어 (과장)
    'exaggeration': {
        'description': '과장 수식어',
        'patterns': [
            r'역대급',
            r'초대박',
            r'대형',
            r'초특급',
            r'역대\s?최',
            r'사상\s?최',
            r'전무후무',
            r'초유의',
            r'전례\s?없는',
            r'미증유',
            r'기막힌',
            r'엄청난',
        ]
    },
}


def analyze_title(title):
    """제목에서 정보 부족 요소를 분석"""
    if not isinstance(title, str) or not title.strip():
        return {'empty_title': True}
    
    results = {'empty_title': False}
    
    for category, info in MISSING_INFO_PATTERNS.items():
        found = False
        for pattern in info['patterns']:
            if re.search(pattern, title, re.IGNORECASE):
                found = True
                break
        results[category] = found
    
    # 제목 길이 분석
    results['title_length'] = len(title)
    results['too_short'] = len(title) < 10  # 10자 미만은 정보 부족
    results['too_long'] = len(title) > 100  # 100자 초과
    
    return results


def process_json_file(filepath):
    """JSON 파일 하나를 처리"""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        source_info = data.get('sourceDataInfo', {})
        label_info = data.get('labeledDataInfo', {})
        
        title = source_info.get('newsTitle', '')
        clickbait_label = label_info.get('clickbaitClass', -1)
        
        analysis = analyze_title(title)
        analysis['clickbait_label'] = clickbait_label
        analysis['title'] = title
        
        return analysis
    except Exception as e:
        return {'error': str(e)}


def main():
    base_path = '/data1/home/wngjs9155/workspace/TRAITHON2025/data/clickbait/146.낚시성_기사_탐지_데이터/01-1.정식개방데이터'
    output_dir = '/data1/home/wngjs9155/workspace/TRAITHON2025/experiments/clickbait_detection'
    
    # 모든 JSON 파일 수집
    print("JSON 파일 수집 중...")
    all_files = []
    
    for split in ['Training', 'Validation']:
        split_path = os.path.join(base_path, split)
        if os.path.exists(split_path):
            for root, dirs, files in os.walk(split_path):
                for f in files:
                    if f.endswith('.json'):
                        all_files.append(os.path.join(root, f))
    
    print(f"총 {len(all_files):,}개 파일 발견")
    
    # 분석 실행
    print("\n제목 분석 중...")
    results = []
    
    for i, filepath in enumerate(all_files):
        result = process_json_file(filepath)
        results.append(result)
        
        if (i + 1) % 100000 == 0:
            print(f"  처리 중: {i+1:,} / {len(all_files):,}")
    
    print(f"\n분석 완료: {len(results):,}개")
    
    # 오류 제외
    valid_results = [r for r in results if 'error' not in r]
    error_count = len(results) - len(valid_results)
    print(f"유효 데이터: {len(valid_results):,}개 (오류: {error_count:,}개)")
    
    # 통계 계산
    print("\n" + "="*80)
    print("제목 정보 부족 요소 분석 결과")
    print("="*80)
    
    total = len(valid_results)
    
    # 전체 통계
    stats = defaultdict(lambda: {'total': 0, 'clickbait': 0, 'non_clickbait': 0})
    
    for r in valid_results:
        clickbait = r.get('clickbait_label', 0) == 1
        
        for category in MISSING_INFO_PATTERNS.keys():
            if r.get(category, False):
                stats[category]['total'] += 1
                if clickbait:
                    stats[category]['clickbait'] += 1
                else:
                    stats[category]['non_clickbait'] += 1
        
        # 추가 지표
        if r.get('empty_title', False):
            stats['empty_title']['total'] += 1
            if clickbait:
                stats['empty_title']['clickbait'] += 1
            else:
                stats['empty_title']['non_clickbait'] += 1
        
        if r.get('too_short', False):
            stats['too_short']['total'] += 1
            if clickbait:
                stats['too_short']['clickbait'] += 1
            else:
                stats['too_short']['non_clickbait'] += 1
    
    # 결과 출력
    print(f"\n{'부족 요소':<40} {'전체':>12} {'비율':>8} {'Clickbait':>12} {'Non-CB':>12} {'CB비율':>8}")
    print("-"*100)
    
    # 카테고리별 설명 추가
    category_desc = {k: v['description'] for k, v in MISSING_INFO_PATTERNS.items()}
    category_desc['empty_title'] = '빈 제목'
    category_desc['too_short'] = '너무 짧은 제목 (<10자)'
    
    # 정렬 (전체 빈도 기준)
    sorted_stats = sorted(stats.items(), key=lambda x: x[1]['total'], reverse=True)
    
    stat_rows = []
    for category, counts in sorted_stats:
        desc = category_desc.get(category, category)
        total_count = counts['total']
        cb_count = counts['clickbait']
        ncb_count = counts['non_clickbait']
        pct = total_count / total * 100
        cb_ratio = cb_count / total_count * 100 if total_count > 0 else 0
        
        print(f"{desc:<40} {total_count:>12,} {pct:>7.2f}% {cb_count:>12,} {ncb_count:>12,} {cb_ratio:>7.1f}%")
        
        stat_rows.append({
            'category': category,
            'description': desc,
            'total': total_count,
            'percentage': pct,
            'clickbait': cb_count,
            'non_clickbait': ncb_count,
            'clickbait_ratio': cb_ratio
        })
    
    print("-"*100)
    print(f"{'전체 기사 수':<40} {total:>12,}")
    
    # 복합 부족 요소 분석
    print("\n" + "="*80)
    print("복합 정보 부족 분석 (여러 요소가 함께 있는 경우)")
    print("="*80)
    
    missing_count_dist = Counter()
    for r in valid_results:
        count = sum(1 for cat in MISSING_INFO_PATTERNS.keys() if r.get(cat, False))
        missing_count_dist[count] += 1
    
    print(f"\n{'부족 요소 개수':<20} {'기사 수':>15} {'비율':>10}")
    print("-"*50)
    for count in sorted(missing_count_dist.keys()):
        num = missing_count_dist[count]
        pct = num / total * 100
        print(f"{count}개{'':<17} {num:>15,} {pct:>9.2f}%")
    
    # Clickbait vs Non-clickbait 비교
    print("\n" + "="*80)
    print("Clickbait vs Non-clickbait 정보 부족 비교")
    print("="*80)
    
    cb_total = sum(1 for r in valid_results if r.get('clickbait_label') == 1)
    ncb_total = sum(1 for r in valid_results if r.get('clickbait_label') == 0)
    
    print(f"\nClickbait 기사: {cb_total:,}개")
    print(f"Non-clickbait 기사: {ncb_total:,}개")
    
    print(f"\n{'부족 요소':<40} {'CB 비율':>10} {'Non-CB 비율':>12} {'차이':>10}")
    print("-"*80)
    
    for category, counts in sorted_stats:
        desc = category_desc.get(category, category)
        cb_pct = counts['clickbait'] / cb_total * 100 if cb_total > 0 else 0
        ncb_pct = counts['non_clickbait'] / ncb_total * 100 if ncb_total > 0 else 0
        diff = cb_pct - ncb_pct
        
        sign = '+' if diff > 0 else ''
        print(f"{desc:<40} {cb_pct:>9.2f}% {ncb_pct:>11.2f}% {sign}{diff:>9.2f}%")
    
    # CSV 저장
    stats_df = pd.DataFrame(stat_rows)
    stats_path = os.path.join(output_dir, 'title_missing_info_stats.csv')
    stats_df.to_csv(stats_path, index=False, encoding='utf-8-sig')
    print(f"\n\n통계 CSV 저장: {stats_path}")
    
    # 예시 출력
    print("\n" + "="*80)
    print("각 부족 요소별 제목 예시 (5개씩)")
    print("="*80)
    
    for category, info in MISSING_INFO_PATTERNS.items():
        examples = []
        for r in valid_results:
            if r.get(category, False) and len(examples) < 5:
                examples.append(r.get('title', ''))
        
        if examples:
            print(f"\n[{info['description']}]")
            for i, ex in enumerate(examples, 1):
                print(f"  {i}. {ex[:80]}{'...' if len(ex) > 80 else ''}")
    
    print("\n완료!")


if __name__ == '__main__':
    main()
