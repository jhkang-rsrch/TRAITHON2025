#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
시간에 따른 신조어/은어 및 단어 분포 변화 분석
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import re
import os
from collections import Counter, defaultdict

import matplotlib.font_manager as fm

# 한글 폰트 설정 - Noto Serif CJK KR 직접 지정
font_path = '/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc'
font_prop = fm.FontProperties(fname=font_path)
plt.rcParams['font.family'] = font_prop.get_name()
plt.rcParams['axes.unicode_minus'] = False

# 폰트 매니저에 등록
fm.fontManager.addfont(font_path)

# 신조어/은어 리스트 (연도별 유행어 포함)
NEOLOGISMS = {
    # 2010년대 초반
    '멘붕': '2010s',
    '안습': '2010s', 
    '헐': '2010s',
    '대박': '2010s',
    '짱': '2010s',
    '캡': '2010s',
    
    # 2010년대 중반
    '갑질': '2014',
    '금수저': '2015',
    '흙수저': '2015',
    '헬조선': '2015',
    '각': '2015',
    '인정': '2015',
    '실화': '2016',
    '레전드': '2016',
    
    # 2010년대 후반
    '워라밸': '2017',
    '소확행': '2018',
    '갓': '2018',
    '인싸': '2018',
    '아싸': '2018',
    '꿀잼': '2018',
    '노잼': '2018',
    'FLEX': '2019',
    '플렉스': '2019',
    '머선129': '2019',
    
    # 2020년대
    '집콕': '2020',
    '확찐자': '2020',
    'MZ': '2020',
    '오운완': '2021',
    '갓생': '2022',
    '당근': '2022',
    '뇌절': '2022',
}

# 클릭베이트 관련 표현
CLICKBAIT_EXPRESSIONS = [
    '충격', '경악', '논란', '발칵', '폭로', '폭탄', '대박', '헐',
    '결국', '실화', '레전드', '미쳤', 'ㄷㄷ', 'ㅋㅋ', '와', '헉',
    '속보', '단독', '긴급', '최초', '폭발', '터졌', '난리',
    '진실', '비밀', '충격적', '믿기힘든', '놀라운', '경악할',
    '알고보니', '뒤집어', '발각', '적발', '드러나', '밝혀져'
]

# 감정 표현 (은어/신조어 포함)
EMOTION_EXPRESSIONS = {
    'positive': ['대박', '짱', '갓', '꿀잼', '인정', '레전드', '소확행', '갓생', '오운완'],
    'negative': ['멘붕', '안습', '헬조선', '노잼', '흙수저', '뇌절', '답답', '짜증'],
    'neutral': ['실화', '각', '워라밸', '인싸', '아싸', '집콕', 'MZ']
}


def extract_korean_words(text):
    """한글 단어만 추출 (2글자 이상)"""
    if not isinstance(text, str):
        return []
    # 한글만 추출
    korean_pattern = re.compile(r'[가-힣]+')
    words = korean_pattern.findall(text)
    # 2글자 이상만 반환
    return [w for w in words if len(w) >= 2]


def count_pattern(text, patterns):
    """텍스트에서 패턴 출현 횟수 계산"""
    if not isinstance(text, str):
        return 0
    count = 0
    for pattern in patterns:
        count += len(re.findall(pattern, text, re.IGNORECASE))
    return count


def main():
    data_dir = '/data1/home/wngjs9155/workspace/TRAITHON2025/data/clickbait_with_date'
    output_dir = '/data1/home/wngjs9155/workspace/TRAITHON2025/experiments/clickbait_detection'
    
    # 데이터 로드
    print("데이터 로드 중...")
    df = pd.read_csv(os.path.join(data_dir, 'clickbait_with_date_filtered.csv'))
    df['extracted_date'] = pd.to_datetime(df['extracted_date'])
    df['year'] = df['extracted_date'].dt.year
    
    print(f"전체 데이터: {len(df):,}개")
    
    years = sorted(df['year'].unique())
    
    # ========================================
    # 1. 신조어/은어 연도별 출현 빈도 분석
    # ========================================
    print("\n신조어/은어 분석 중...")
    
    neologism_yearly = defaultdict(lambda: defaultdict(int))
    
    for _, row in df.iterrows():
        year = row['year']
        text = str(row['title']) + ' ' + str(row['content'])
        
        for word in NEOLOGISMS.keys():
            if word in text:
                neologism_yearly[word][year] += 1
    
    # 출현 빈도가 높은 신조어 선택 (상위 15개)
    total_counts = {word: sum(yearly.values()) for word, yearly in neologism_yearly.items()}
    top_neologisms = sorted(total_counts.items(), key=lambda x: x[1], reverse=True)[:15]
    
    print("\n신조어/은어 출현 빈도 (상위 15개):")
    for word, count in top_neologisms:
        print(f"  {word}: {count:,}회")
    
    # ========================================
    # 2. 클릭베이트 표현 연도별 변화
    # ========================================
    print("\n클릭베이트 표현 분석 중...")
    
    clickbait_expr_yearly = defaultdict(lambda: defaultdict(int))
    
    for _, row in df.iterrows():
        year = row['year']
        text = str(row['title'])  # 제목에서만 분석
        
        for expr in CLICKBAIT_EXPRESSIONS:
            if expr in text:
                clickbait_expr_yearly[expr][year] += 1
    
    # 상위 10개 클릭베이트 표현
    total_expr_counts = {expr: sum(yearly.values()) for expr, yearly in clickbait_expr_yearly.items()}
    top_expressions = sorted(total_expr_counts.items(), key=lambda x: x[1], reverse=True)[:10]
    
    print("\n클릭베이트 표현 빈도 (상위 10개):")
    for expr, count in top_expressions:
        print(f"  {expr}: {count:,}회")
    
    # ========================================
    # 3. 연도별 전체 어휘 다양성 분석
    # ========================================
    print("\n어휘 다양성 분석 중...")
    
    yearly_vocab = defaultdict(Counter)
    yearly_article_count = defaultdict(int)
    
    for _, row in df.iterrows():
        year = row['year']
        text = str(row['title']) + ' ' + str(row['content'])
        words = extract_korean_words(text)
        yearly_vocab[year].update(words)
        yearly_article_count[year] += 1
    
    # 어휘 다양성 지표 계산
    vocab_stats = {}
    for year in years:
        vocab = yearly_vocab[year]
        total_words = sum(vocab.values())
        unique_words = len(vocab)
        ttr = unique_words / total_words if total_words > 0 else 0  # Type-Token Ratio
        vocab_stats[year] = {
            'total_words': total_words,
            'unique_words': unique_words,
            'ttr': ttr,
            'articles': yearly_article_count[year]
        }
    
    # ========================================
    # 시각화
    # ========================================
    print("\n시각화 생성 중...")
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 1. 신조어 연도별 출현 히트맵
    ax1 = axes[0, 0]
    top_neo_words = [w for w, _ in top_neologisms[:10]]
    heatmap_data = np.zeros((len(top_neo_words), len(years)))
    
    for i, word in enumerate(top_neo_words):
        for j, year in enumerate(years):
            heatmap_data[i, j] = neologism_yearly[word].get(year, 0)
    
    # 행별 정규화 (각 단어별 최대값 기준)
    heatmap_normalized = np.zeros_like(heatmap_data)
    for i in range(len(top_neo_words)):
        max_val = heatmap_data[i].max()
        if max_val > 0:
            heatmap_normalized[i] = heatmap_data[i] / max_val
    
    im1 = ax1.imshow(heatmap_normalized, cmap='YlOrRd', aspect='auto')
    ax1.set_xticks(range(len(years)))
    ax1.set_xticklabels([str(y) for y in years], rotation=45, ha='right')
    ax1.set_yticks(range(len(top_neo_words)))
    ax1.set_yticklabels(top_neo_words)
    ax1.set_title('Neologism/Slang Trends Over Time (Normalized)', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Year')
    plt.colorbar(im1, ax=ax1, label='Normalized Frequency')
    
    # 2. 클릭베이트 표현 연도별 변화
    ax2 = axes[0, 1]
    top_expr_words = [e for e, _ in top_expressions[:6]]
    
    for expr in top_expr_words:
        yearly_counts = [clickbait_expr_yearly[expr].get(y, 0) for y in years]
        # 기사 수로 정규화
        normalized_counts = [c / yearly_article_count[y] * 100 if yearly_article_count[y] > 0 else 0 
                           for c, y in zip(yearly_counts, years)]
        ax2.plot(years, normalized_counts, marker='o', label=expr, linewidth=2, markersize=5)
    
    ax2.set_xlabel('Year', fontsize=11)
    ax2.set_ylabel('Usage Rate (%)', fontsize=11)
    ax2.set_title('Clickbait Expression Trends', fontsize=12, fontweight='bold')
    ax2.legend(loc='upper left', fontsize=9)
    ax2.grid(alpha=0.3)
    ax2.set_xticks(years)
    ax2.set_xticklabels([str(y) for y in years], rotation=45)
    
    # 3. 어휘 다양성 (TTR) 변화
    ax3 = axes[1, 0]
    ttr_values = [vocab_stats[y]['ttr'] * 100 for y in years]
    unique_words = [vocab_stats[y]['unique_words'] for y in years]
    
    ax3_twin = ax3.twinx()
    
    line1 = ax3.plot(years, ttr_values, 'b-o', label='TTR (%)', linewidth=2, markersize=8)
    line2 = ax3_twin.plot(years, unique_words, 'g-s', label='Unique Words', linewidth=2, markersize=8)
    
    ax3.set_xlabel('Year', fontsize=11)
    ax3.set_ylabel('Type-Token Ratio (%)', color='b', fontsize=11)
    ax3_twin.set_ylabel('Unique Words Count', color='g', fontsize=11)
    ax3.set_title('Vocabulary Diversity Over Time', fontsize=12, fontweight='bold')
    ax3.tick_params(axis='y', labelcolor='b')
    ax3_twin.tick_params(axis='y', labelcolor='g')
    ax3.set_xticks(years)
    ax3.set_xticklabels([str(y) for y in years], rotation=45)
    ax3.grid(alpha=0.3)
    
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax3.legend(lines, labels, loc='upper right')
    
    # 4. 신조어 첫 등장 vs 피크 분석
    ax4 = axes[1, 1]
    
    # 각 신조어별 피크 연도 계산
    peak_data = []
    for word in top_neo_words:
        yearly_data = neologism_yearly[word]
        if yearly_data:
            peak_year = max(yearly_data.keys(), key=lambda y: yearly_data[y])
            first_year = min([y for y in yearly_data.keys() if yearly_data[y] > 0])
            total = sum(yearly_data.values())
            peak_data.append({
                'word': word,
                'first_year': first_year,
                'peak_year': peak_year,
                'total': total,
                'origin': NEOLOGISMS.get(word, 'unknown')
            })
    
    # 피크 연도별 색상
    colors = plt.cm.viridis(np.linspace(0, 1, len(peak_data)))
    
    for i, data in enumerate(peak_data):
        ax4.barh(i, data['total'], color=colors[i], alpha=0.7)
        ax4.text(data['total'] + 5, i, f"Peak: {data['peak_year']}", va='center', fontsize=9)
    
    ax4.set_yticks(range(len(peak_data)))
    ax4.set_yticklabels([d['word'] for d in peak_data])
    ax4.set_xlabel('Total Occurrences', fontsize=11)
    ax4.set_title('Neologism Usage & Peak Year', fontsize=12, fontweight='bold')
    ax4.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    
    # PNG 저장
    plot_path = os.path.join(output_dir, 'neologism_word_distribution_over_time.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"\n시각화 저장 완료: {plot_path}")
    
    # ========================================
    # 추가 분석: 단어 분포 이동 (Semantic Drift)
    # ========================================
    print("\n" + "="*70)
    print("단어 분포 변화 분석")
    print("="*70)
    
    # 시기별로 나눠서 비교 (초기 vs 후기)
    early_years = [y for y in years if y <= 2015]
    late_years = [y for y in years if y >= 2019]
    
    early_vocab = Counter()
    late_vocab = Counter()
    
    for year in early_years:
        early_vocab.update(yearly_vocab[year])
    for year in late_years:
        late_vocab.update(yearly_vocab[year])
    
    # 새롭게 등장한 단어 (후기에만 있는 단어)
    new_words = set(late_vocab.keys()) - set(early_vocab.keys())
    new_words_sorted = sorted([(w, late_vocab[w]) for w in new_words], key=lambda x: x[1], reverse=True)[:20]
    
    print(f"\n2019년 이후 새롭게 등장한 주요 단어 (상위 20개):")
    for word, count in new_words_sorted:
        print(f"  {word}: {count:,}회")
    
    # 사라진 단어 (초기에 있었지만 후기에 없는 단어)
    disappeared_words = set(early_vocab.keys()) - set(late_vocab.keys())
    disappeared_sorted = sorted([(w, early_vocab[w]) for w in disappeared_words], key=lambda x: x[1], reverse=True)[:20]
    
    print(f"\n2015년 이전에 있었지만 2019년 이후 사라진 단어 (상위 20개):")
    for word, count in disappeared_sorted:
        print(f"  {word}: {count:,}회")
    
    # 사용 빈도가 증가한 단어
    print(f"\n사용 빈도가 크게 증가한 단어:")
    common_words = set(early_vocab.keys()) & set(late_vocab.keys())
    
    # 정규화된 빈도 변화 계산
    early_total = sum(early_vocab.values())
    late_total = sum(late_vocab.values())
    
    freq_changes = []
    for word in common_words:
        early_freq = early_vocab[word] / early_total
        late_freq = late_vocab[word] / late_total
        if early_freq > 0:
            change_ratio = late_freq / early_freq
            if early_vocab[word] >= 10 and late_vocab[word] >= 10:  # 최소 빈도 필터
                freq_changes.append((word, change_ratio, early_vocab[word], late_vocab[word]))
    
    # 증가 상위 15개
    increased = sorted(freq_changes, key=lambda x: x[1], reverse=True)[:15]
    print("\n빈도 증가 (2015 이전 → 2019 이후):")
    for word, ratio, early_c, late_c in increased:
        print(f"  {word}: {ratio:.2f}배 증가 ({early_c} → {late_c})")
    
    # 감소 상위 15개
    decreased = sorted(freq_changes, key=lambda x: x[1])[:15]
    print("\n빈도 감소 (2015 이전 → 2019 이후):")
    for word, ratio, early_c, late_c in decreased:
        print(f"  {word}: {ratio:.2f}배 ({early_c} → {late_c})")
    
    print("\n완료!")


if __name__ == '__main__':
    main()
