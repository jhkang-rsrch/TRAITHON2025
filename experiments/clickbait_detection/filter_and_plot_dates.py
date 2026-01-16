#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
2023년 이후 데이터 필터링 및 기간별 기사 분포 시각화
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime
import os

# 한글 폰트 설정
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False


def main():
    data_dir = '/data1/home/wngjs9155/workspace/TRAITHON2025/data/clickbait_with_date'
    output_dir = '/data1/home/wngjs9155/workspace/TRAITHON2025/experiments/clickbait_detection'
    
    # 데이터 로드
    print("데이터 로드 중...")
    df = pd.read_csv(os.path.join(data_dir, 'clickbait_with_date.csv'))
    print(f"원본 데이터: {len(df):,}개")
    
    # 날짜 변환
    df['extracted_date'] = pd.to_datetime(df['extracted_date'])
    
    # 2023년 이후 데이터 필터링 (2023년 12월 31일까지만 포함)
    cutoff_date = datetime(2023, 12, 31)
    df_filtered = df[df['extracted_date'] <= cutoff_date].copy()
    
    removed_count = len(df) - len(df_filtered)
    print(f"2024년 이후 데이터 제거: {removed_count:,}개")
    print(f"필터링 후 데이터: {len(df_filtered):,}개")
    
    # 필터링된 데이터 저장
    filtered_csv_path = os.path.join(data_dir, 'clickbait_with_date_filtered.csv')
    filtered_json_path = os.path.join(data_dir, 'clickbait_with_date_filtered.json')
    
    df_filtered.to_csv(filtered_csv_path, index=False, encoding='utf-8-sig')
    df_filtered.to_json(filtered_json_path, orient='records', force_ascii=False, indent=2, date_format='iso')
    print(f"\n필터링된 데이터 저장:")
    print(f"  - CSV: {filtered_csv_path}")
    print(f"  - JSON: {filtered_json_path}")
    
    # 날짜 범위 출력
    print(f"\n날짜 범위: {df_filtered['extracted_date'].min().strftime('%Y-%m-%d')} ~ {df_filtered['extracted_date'].max().strftime('%Y-%m-%d')}")
    
    # ========================================
    # 시각화: 월별 기사 분포
    # ========================================
    print("\n시각화 생성 중...")
    
    # 월별 집계
    df_filtered['year_month'] = df_filtered['extracted_date'].dt.to_period('M')
    monthly_counts = df_filtered.groupby('year_month').size()
    monthly_counts.index = monthly_counts.index.to_timestamp()
    
    # Clickbait vs Non-clickbait 분리
    df_clickbait = df_filtered[df_filtered['clickbait_label'] == 1]
    df_non_clickbait = df_filtered[df_filtered['clickbait_label'] == 0]
    
    monthly_clickbait = df_clickbait.groupby(df_clickbait['extracted_date'].dt.to_period('M')).size()
    monthly_non_clickbait = df_non_clickbait.groupby(df_non_clickbait['extracted_date'].dt.to_period('M')).size()
    monthly_clickbait.index = monthly_clickbait.index.to_timestamp()
    monthly_non_clickbait.index = monthly_non_clickbait.index.to_timestamp()
    
    # Figure 생성
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    
    # 1. 전체 월별 기사 수
    ax1 = axes[0]
    ax1.bar(monthly_counts.index, monthly_counts.values, width=20, color='steelblue', alpha=0.7)
    ax1.set_xlabel('Date', fontsize=12)
    ax1.set_ylabel('Number of Articles', fontsize=12)
    ax1.set_title('Monthly Article Distribution (with Extracted Dates)', fontsize=14, fontweight='bold')
    ax1.xaxis.set_major_locator(mdates.YearLocator())
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    ax1.xaxis.set_minor_locator(mdates.MonthLocator(interval=3))
    ax1.grid(axis='y', alpha=0.3)
    ax1.tick_params(axis='x', rotation=0)
    
    # 2. Clickbait vs Non-clickbait 비교
    ax2 = axes[1]
    width = 10
    
    # 두 시리즈의 인덱스 통일
    all_months = monthly_counts.index
    clickbait_values = [monthly_clickbait.get(m, 0) for m in all_months]
    non_clickbait_values = [monthly_non_clickbait.get(m, 0) for m in all_months]
    
    x = range(len(all_months))
    ax2.bar([i - 0.2 for i in x], clickbait_values, width=0.4, label='Clickbait', color='coral', alpha=0.7)
    ax2.bar([i + 0.2 for i in x], non_clickbait_values, width=0.4, label='Non-clickbait', color='seagreen', alpha=0.7)
    
    # x축 레이블 설정 (1년 단위)
    year_indices = []
    year_labels = []
    for i, m in enumerate(all_months):
        if m.month == 1:
            year_indices.append(i)
            year_labels.append(m.strftime('%Y'))
    
    ax2.set_xticks(year_indices)
    ax2.set_xticklabels(year_labels)
    ax2.set_xlabel('Date', fontsize=12)
    ax2.set_ylabel('Number of Articles', fontsize=12)
    ax2.set_title('Monthly Article Distribution by Label', fontsize=14, fontweight='bold')
    ax2.legend(loc='upper right')
    ax2.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    
    # PNG 저장
    plot_path = os.path.join(output_dir, 'article_distribution_by_date.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"\n시각화 저장 완료: {plot_path}")
    
    # 추가 통계
    print("\n" + "="*60)
    print("필터링된 데이터 통계")
    print("="*60)
    print(f"전체 기사 수: {len(df_filtered):,}개")
    print(f"  - Clickbait: {len(df_clickbait):,}개 ({len(df_clickbait)/len(df_filtered)*100:.1f}%)")
    print(f"  - Non-clickbait: {len(df_non_clickbait):,}개 ({len(df_non_clickbait)/len(df_filtered)*100:.1f}%)")
    
    print(f"\n연도별 분포:")
    yearly = df_filtered.groupby(df_filtered['extracted_date'].dt.year).size()
    for year, count in yearly.items():
        print(f"  {int(year)}년: {count:,}개")
    
    print("\n완료!")


if __name__ == '__main__':
    main()
