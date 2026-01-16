#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
월 단위로 급증하는 단어(Spike) 분석
- 특정 월에 갑자기 튀는 단어 분포 탐지
"""

import os
import re
import matplotlib
matplotlib.use('Agg')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from collections import defaultdict, Counter
from konlpy.tag import Okt
from scipy import stats

# 한글 폰트 설정
font_path = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
font_prop = fm.FontProperties(fname=font_path)
plt.rcParams['font.family'] = 'Noto Sans CJK KR'
plt.rcParams['axes.unicode_minus'] = False

# 폰트 매니저에 폰트 추가
fm.fontManager.addfont(font_path)


def extract_nouns(text, okt):
    """명사 추출"""
    try:
        nouns = okt.nouns(str(text))
        # 2글자 이상만
        return [n for n in nouns if len(n) >= 2]
    except:
        return []


def calculate_word_spike_score(word_monthly_counts, word, month_idx):
    """
    특정 월의 단어 빈도가 이전 대비 얼마나 급증했는지 계산
    """
    counts = word_monthly_counts[word]
    if month_idx == 0 or len(counts) <= 1:
        return 0
    
    # 해당 월까지의 이전 평균과 표준편차
    prev_counts = [counts.get(i, 0) for i in range(month_idx)]
    if len(prev_counts) == 0 or sum(prev_counts) == 0:
        return counts.get(month_idx, 0) * 10  # 처음 등장시 높은 점수
    
    mean_prev = np.mean(prev_counts)
    std_prev = np.std(prev_counts) if np.std(prev_counts) > 0 else 1
    
    current = counts.get(month_idx, 0)
    
    # Z-score 계산
    z_score = (current - mean_prev) / std_prev
    
    return z_score


def main():
    data_dir = '/data1/home/wngjs9155/workspace/TRAITHON2025/data/clickbait_with_date'
    output_dir = '/data1/home/wngjs9155/workspace/TRAITHON2025/experiments/clickbait_detection'
    
    print("데이터 로드 중...")
    df = pd.read_csv(os.path.join(data_dir, 'clickbait_with_date_filtered.csv'))
    df['extracted_date'] = pd.to_datetime(df['extracted_date'])
    df['year_month'] = df['extracted_date'].dt.to_period('M')
    
    print(f"전체 데이터: {len(df):,}개")
    
    # 월별 정렬
    months = sorted(df['year_month'].unique())
    month_to_idx = {m: i for i, m in enumerate(months)}
    
    print(f"분석 기간: {months[0]} ~ {months[-1]} ({len(months)}개월)")
    
    # 형태소 분석기
    print("\n형태소 분석 중... (시간이 걸릴 수 있습니다)")
    okt = Okt()
    
    # 월별 단어 빈도 계산
    monthly_word_counts = defaultdict(Counter)  # month -> word -> count
    word_monthly_counts = defaultdict(dict)  # word -> month_idx -> count
    monthly_total_articles = Counter()  # month -> article count
    
    for idx, row in df.iterrows():
        if idx % 1000 == 0:
            print(f"  처리 중: {idx:,}/{len(df):,}")
        
        month = row['year_month']
        month_idx = month_to_idx[month]
        title = row['title']
        
        nouns = extract_nouns(title, okt)
        monthly_word_counts[month].update(nouns)
        monthly_total_articles[month] += 1
        
        for noun in set(nouns):  # 중복 제거
            if noun not in word_monthly_counts:
                word_monthly_counts[noun] = {}
            word_monthly_counts[noun][month_idx] = word_monthly_counts[noun].get(month_idx, 0) + 1
    
    print(f"\n총 고유 단어 수: {len(word_monthly_counts):,}개")
    
    # 스파이크 분석
    print("\n스파이크 분석 중...")
    
    # 최소 빈도 조건: 전체 기간 동안 10회 이상 등장한 단어만
    min_total_count = 10
    filtered_words = {w: counts for w, counts in word_monthly_counts.items() 
                      if sum(counts.values()) >= min_total_count}
    
    print(f"분석 대상 단어: {len(filtered_words):,}개 (최소 {min_total_count}회 이상 등장)")
    
    # 각 월별 스파이크 단어 찾기
    monthly_spikes = {}  # month_idx -> [(word, z_score, count, prev_avg), ...]
    
    for month_idx in range(len(months)):
        spikes = []
        
        for word, counts in filtered_words.items():
            current_count = counts.get(month_idx, 0)
            
            if current_count < 3:  # 최소 3회 이상 등장
                continue
            
            # 이전 6개월 평균 대비 비교
            lookback = 6
            prev_indices = [i for i in range(max(0, month_idx - lookback), month_idx)]
            
            if len(prev_indices) == 0:
                continue
            
            prev_counts = [counts.get(i, 0) for i in prev_indices]
            prev_mean = np.mean(prev_counts)
            prev_std = np.std(prev_counts) if len(prev_counts) > 1 else 1
            
            if prev_std == 0:
                prev_std = 1
            
            # Z-score
            z_score = (current_count - prev_mean) / prev_std
            
            # 비율 변화
            if prev_mean > 0:
                ratio = current_count / prev_mean
            else:
                ratio = current_count * 10
            
            # 스파이크 조건: z-score > 2 또는 이전 평균의 3배 이상
            if z_score > 2 or (prev_mean > 0 and ratio >= 3):
                spikes.append({
                    'word': word,
                    'z_score': z_score,
                    'count': current_count,
                    'prev_avg': prev_mean,
                    'ratio': ratio
                })
        
        # Z-score 기준 정렬
        spikes.sort(key=lambda x: x['z_score'], reverse=True)
        monthly_spikes[month_idx] = spikes[:20]  # 상위 20개
    
    # 결과 저장
    print("\n결과 저장 중...")
    
    # CSV로 저장
    results = []
    for month_idx, spikes in monthly_spikes.items():
        month = months[month_idx]
        for spike in spikes:
            results.append({
                'year_month': str(month),
                'word': spike['word'],
                'count': spike['count'],
                'prev_6m_avg': round(spike['prev_avg'], 2),
                'z_score': round(spike['z_score'], 2),
                'increase_ratio': round(spike['ratio'], 2)
            })
    
    results_df = pd.DataFrame(results)
    csv_path = os.path.join(output_dir, 'monthly_word_spikes.csv')
    results_df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"CSV 저장: {csv_path}")
    
    # 시각화 1: 상위 스파이크 월 표시
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 스파이크가 많은 월 찾기
    spike_months = [(idx, len(spikes), spikes) for idx, spikes in monthly_spikes.items() if len(spikes) > 0]
    spike_months.sort(key=lambda x: x[1], reverse=True)
    
    # 상위 4개 월의 스파이크 시각화
    top_spike_months = spike_months[:4]
    
    for ax_idx, (month_idx, spike_count, spikes) in enumerate(top_spike_months):
        ax = axes[ax_idx // 2, ax_idx % 2]
        month = months[month_idx]
        
        # 상위 10개 스파이크 단어
        top_spikes = spikes[:10]
        words = [s['word'] for s in top_spikes]
        z_scores = [s['z_score'] for s in top_spikes]
        counts = [s['count'] for s in top_spikes]
        
        # 영어로 표시하기 위해 인덱스 사용
        y_pos = range(len(words))
        
        bars = ax.barh(y_pos, z_scores, color='coral', alpha=0.7)
        ax.set_yticks(y_pos)
        ax.set_yticklabels([f'Word_{i+1} (n={counts[i]})' for i in range(len(words))])
        ax.set_xlabel('Z-Score (Spike Intensity)')
        ax.set_title(f'{month} - Top Spike Words\n({spike_count} spike words detected)', fontweight='bold')
        ax.axvline(x=2, color='red', linestyle='--', alpha=0.5, label='Z=2 threshold')
        ax.grid(axis='x', alpha=0.3)
        
        # 실제 단어를 바 옆에 표시 (한글)
        for i, (bar, word) in enumerate(zip(bars, words)):
            ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2, 
                   word, va='center', fontsize=9)
    
    plt.suptitle('Monthly Word Spike Analysis\n(Words with sudden frequency increase)', 
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    plot_path = os.path.join(output_dir, 'monthly_word_spikes_top4.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"시각화 저장: {plot_path}")
    
    # 시각화 2: 시간별 스파이크 히트맵
    fig2, ax2 = plt.subplots(figsize=(20, 8))
    
    # 연도-월 매트릭스
    spike_intensity = []
    month_labels = []
    
    for month_idx in range(len(months)):
        spikes = monthly_spikes.get(month_idx, [])
        # 상위 5개 스파이크의 평균 z-score
        if spikes:
            intensity = np.mean([s['z_score'] for s in spikes[:5]])
        else:
            intensity = 0
        spike_intensity.append(intensity)
        month_labels.append(str(months[month_idx]))
    
    # 막대 그래프
    colors = ['red' if x > 5 else 'orange' if x > 3 else 'skyblue' for x in spike_intensity]
    ax2.bar(range(len(spike_intensity)), spike_intensity, color=colors, alpha=0.7)
    
    # x축 레이블 (1년 단위)
    year_ticks = []
    year_labels = []
    for i, month in enumerate(months):
        if month.month == 1:
            year_ticks.append(i)
            year_labels.append(str(month.year))
    
    ax2.set_xticks(year_ticks)
    ax2.set_xticklabels(year_labels)
    ax2.set_xlabel('Year')
    ax2.set_ylabel('Average Spike Intensity (Z-Score of Top 5 Words)')
    ax2.set_title('Monthly Word Spike Intensity Over Time\n(Red: High spike, Orange: Medium, Blue: Low)', 
                 fontsize=12, fontweight='bold')
    ax2.axhline(y=3, color='orange', linestyle='--', alpha=0.7, label='Medium threshold')
    ax2.axhline(y=5, color='red', linestyle='--', alpha=0.7, label='High threshold')
    ax2.legend()
    ax2.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    
    plot_path2 = os.path.join(output_dir, 'monthly_word_spike_timeline.png')
    plt.savefig(plot_path2, dpi=150, bbox_inches='tight')
    print(f"시각화 저장: {plot_path2}")
    
    # 시각화 3: 특정 단어의 월별 추이 (상위 급증 단어)
    fig3, axes3 = plt.subplots(3, 2, figsize=(16, 12))
    
    # 전체 기간 동안 가장 큰 스파이크를 기록한 단어들
    all_spikes = []
    for month_idx, spikes in monthly_spikes.items():
        for s in spikes:
            all_spikes.append({
                'month_idx': month_idx,
                'month': str(months[month_idx]),
                **s
            })
    
    all_spikes_df = pd.DataFrame(all_spikes)
    if len(all_spikes_df) > 0:
        top_words = all_spikes_df.nlargest(6, 'z_score')
        
        for ax_idx, (_, row) in enumerate(top_words.iterrows()):
            ax = axes3[ax_idx // 2, ax_idx % 2]
            word = row['word']
            spike_month_idx = row['month_idx']
            
            # 해당 단어의 전체 월별 빈도
            word_counts = filtered_words.get(word, {})
            counts = [word_counts.get(i, 0) for i in range(len(months))]
            
            ax.plot(range(len(counts)), counts, marker='o', markersize=3, linewidth=1.5, color='steelblue')
            ax.axvline(x=spike_month_idx, color='red', linestyle='--', alpha=0.7)
            ax.scatter([spike_month_idx], [counts[spike_month_idx]], color='red', s=100, zorder=5)
            
            ax.set_title(f'"{word}" - Spike at {row["month"]}\n(Z-score: {row["z_score"]:.1f}, Count: {row["count"]})', 
                        fontweight='bold')
            ax.set_xlabel('Month Index')
            ax.set_ylabel('Word Frequency')
            ax.grid(alpha=0.3)
            
            # x축 레이블
            ax.set_xticks(year_ticks)
            ax.set_xticklabels(year_labels, rotation=45)
    
    plt.suptitle('Top 6 Word Spike Cases - Monthly Trend\n(Red line: Spike point)', 
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    plot_path3 = os.path.join(output_dir, 'top_word_spike_trends.png')
    plt.savefig(plot_path3, dpi=150, bbox_inches='tight')
    print(f"시각화 저장: {plot_path3}")
    
    # 통계 출력
    print("\n" + "="*70)
    print("월별 단어 스파이크 분석 결과")
    print("="*70)
    
    total_spikes = sum(len(s) for s in monthly_spikes.values())
    months_with_spikes = sum(1 for s in monthly_spikes.values() if len(s) > 0)
    
    print(f"\n총 감지된 스파이크: {total_spikes}건")
    print(f"스파이크 발생 월: {months_with_spikes}/{len(months)}개월")
    
    print("\n[스파이크가 가장 많은 월 TOP 10]")
    for i, (month_idx, count, spikes) in enumerate(spike_months[:10], 1):
        month = months[month_idx]
        top_word = spikes[0]['word'] if spikes else '-'
        top_zscore = spikes[0]['z_score'] if spikes else 0
        print(f"  {i}. {month}: {count}개 스파이크 (대표: '{top_word}', Z={top_zscore:.1f})")
    
    print("\n[전체 기간 최대 스파이크 단어 TOP 10]")
    if len(all_spikes_df) > 0:
        top10 = all_spikes_df.nlargest(10, 'z_score')
        for i, (_, row) in enumerate(top10.iterrows(), 1):
            print(f"  {i}. '{row['word']}' @ {row['month']}: "
                  f"Z-score={row['z_score']:.1f}, 빈도={row['count']}, "
                  f"이전6개월평균={row['prev_avg']:.1f}, 증가율={row['ratio']:.1f}배")
    
    print("\n완료!")


if __name__ == '__main__':
    main()
