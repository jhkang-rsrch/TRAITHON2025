#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
연예, 정치, 사회 카테고리의 시간대별 데이터 드리프트 분석
"""

import os
import matplotlib
matplotlib.use('Agg')

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
from scipy import stats
from collections import defaultdict

# 폰트 설정
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 10


def detect_drift_points(series, window=3, threshold=2.0):
    """
    Z-score 기반 급격한 변화 감지
    """
    if len(series) < window * 2:
        return []
    
    drift_points = []
    rolling_mean = series.rolling(window=window, center=True).mean()
    rolling_std = series.rolling(window=window, center=True).std()
    
    for i in range(window, len(series) - window):
        if rolling_std.iloc[i] > 0:
            z_score = abs(series.iloc[i] - rolling_mean.iloc[i]) / rolling_std.iloc[i]
            if z_score > threshold:
                drift_points.append(i)
    
    return drift_points


def calculate_drift_metrics(df, category, time_col='year_month'):
    """
    카테고리별 드리프트 메트릭 계산
    """
    cat_df = df[df['category'] == category].copy()
    
    if len(cat_df) == 0:
        return None
    
    # 월별 집계
    monthly = cat_df.groupby(time_col).agg({
        'clickbait_label': ['count', 'mean'],
        'title': lambda x: x.str.len().mean()  # 평균 제목 길이
    }).reset_index()
    
    monthly.columns = ['year_month', 'count', 'clickbait_ratio', 'avg_title_length']
    monthly['year_month'] = pd.to_datetime(monthly['year_month'].astype(str))
    monthly = monthly.sort_values('year_month')
    
    return monthly


def main():
    data_dir = '/data1/home/wngjs9155/workspace/TRAITHON2025/data/clickbait_with_date'
    output_dir = '/data1/home/wngjs9155/workspace/TRAITHON2025/experiments/clickbait_detection'
    
    # 필터링된 데이터 로드
    print("데이터 로드 중...")
    df = pd.read_csv(os.path.join(data_dir, 'clickbait_with_date_filtered.csv'))
    df['extracted_date'] = pd.to_datetime(df['extracted_date'])
    df['year_month'] = df['extracted_date'].dt.to_period('M')
    df['year'] = df['extracted_date'].dt.year
    
    print(f"전체 데이터: {len(df):,}개")
    
    # 분석 대상 카테고리 (영어 매핑)
    target_categories = ['연예', '정치', '사회']
    cat_names_en = {'연예': 'Entertainment', '정치': 'Politics', '사회': 'Society'}
    
    # 카테고리별 데이터 확인
    print("\n카테고리별 데이터 수:")
    for cat in target_categories:
        count = len(df[df['category'] == cat])
        print(f"  {cat}: {count:,}개")
    
    # 드리프트 분석
    print("\n드리프트 분석 중...")
    
    category_data = {}
    for cat in target_categories:
        monthly = calculate_drift_metrics(df, cat)
        if monthly is not None:
            category_data[cat] = monthly
    
    # 시각화 생성
    fig, axes = plt.subplots(4, 3, figsize=(18, 16))
    
    colors = {'연예': '#FF6B6B', '정치': '#4ECDC4', '사회': '#45B7D1'}
    
    for col_idx, cat in enumerate(target_categories):
        if cat not in category_data:
            continue
            
        data = category_data[cat]
        color = colors[cat]
        cat_en = cat_names_en[cat]
        
        # Row 1: 월별 기사 수
        ax1 = axes[0, col_idx]
        ax1.bar(range(len(data)), data['count'], color=color, alpha=0.7)
        ax1.set_title(f'{cat_en} - Monthly Article Count', fontsize=12, fontweight='bold')
        ax1.set_xlabel('Time (Month)')
        ax1.set_ylabel('Article Count')
        
        # 드리프트 포인트 표시
        drift_points = detect_drift_points(data['count'], threshold=2.5)
        for dp in drift_points:
            ax1.axvline(x=dp, color='red', linestyle='--', alpha=0.7, linewidth=1)
        
        # x축 레이블 (1년 단위)
        year_ticks = []
        year_labels = []
        for i, row in data.iterrows():
            if row['year_month'].month == 1:
                year_ticks.append(i)
                year_labels.append(row['year_month'].strftime('%Y'))
        ax1.set_xticks(year_ticks)
        ax1.set_xticklabels(year_labels, rotation=45)
        ax1.grid(axis='y', alpha=0.3)
        
        # Row 2: Clickbait 비율 변화
        ax2 = axes[1, col_idx]
        ax2.plot(range(len(data)), data['clickbait_ratio'] * 100, 
                color=color, linewidth=2, marker='o', markersize=3)
        ax2.axhline(y=50, color='gray', linestyle='--', alpha=0.5)
        ax2.set_title(f'{cat_en} - Clickbait Ratio Change', fontsize=12, fontweight='bold')
        ax2.set_xlabel('Time (Month)')
        ax2.set_ylabel('Clickbait Ratio (%)')
        ax2.set_ylim(0, 100)
        
        # 드리프트 포인트 표시
        drift_points_ratio = detect_drift_points(data['clickbait_ratio'], threshold=2.0)
        for dp in drift_points_ratio:
            ax2.axvline(x=dp, color='red', linestyle='--', alpha=0.7, linewidth=1)
            ax2.annotate('!', xy=(dp, data['clickbait_ratio'].iloc[dp] * 100),
                        fontsize=12, color='red', fontweight='bold')
        
        ax2.set_xticks(year_ticks)
        ax2.set_xticklabels(year_labels, rotation=45)
        ax2.grid(alpha=0.3)
        
        # Row 3: 이동 평균과 변동성
        ax3 = axes[2, col_idx]
        window = 6  # 6개월 이동평균
        
        if len(data) >= window:
            rolling_mean = data['clickbait_ratio'].rolling(window=window, center=True).mean() * 100
            rolling_std = data['clickbait_ratio'].rolling(window=window, center=True).std() * 100
            
            ax3.plot(range(len(data)), data['clickbait_ratio'] * 100, 
                    color=color, alpha=0.3, linewidth=1, label='Actual')
            ax3.plot(range(len(data)), rolling_mean, 
                    color=color, linewidth=2, label=f'{window}M Moving Avg')
            ax3.fill_between(range(len(data)), 
                            rolling_mean - 2*rolling_std, 
                            rolling_mean + 2*rolling_std,
                            color=color, alpha=0.2, label='2 Sigma Range')
        
        ax3.set_title(f'{cat_en} - Moving Average & Volatility', fontsize=12, fontweight='bold')
        ax3.set_xlabel('Time (Month)')
        ax3.set_ylabel('Clickbait Ratio (%)')
        ax3.legend(loc='upper right', fontsize=8)
        ax3.set_xticks(year_ticks)
        ax3.set_xticklabels(year_labels, rotation=45)
        ax3.grid(alpha=0.3)
        
        # Row 4: 연도별 분포 변화 (박스플롯)
        ax4 = axes[3, col_idx]
        cat_df = df[df['category'] == cat].copy()
        
        yearly_data = []
        years_list = sorted(cat_df['year'].unique())
        
        for year in years_list:
            year_df = cat_df[cat_df['year'] == year]
            # 월별 clickbait 비율 계산
            monthly_ratios = year_df.groupby(year_df['extracted_date'].dt.month)['clickbait_label'].mean() * 100
            yearly_data.append(monthly_ratios.values)
        
        bp = ax4.boxplot(yearly_data, labels=[str(y) for y in years_list], patch_artist=True)
        for patch in bp['boxes']:
            patch.set_facecolor(color)
            patch.set_alpha(0.6)
        
        ax4.set_title(f'{cat_en} - Yearly Distribution', fontsize=12, fontweight='bold')
        ax4.set_xlabel('Year')
        ax4.set_ylabel('Monthly Clickbait Ratio (%)')
        ax4.tick_params(axis='x', rotation=45)
        ax4.grid(axis='y', alpha=0.3)
    
    plt.suptitle('Category Data Drift Analysis by Time\n(Red dashed lines: Sudden change detection points)', 
                fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    # PNG 저장
    plot_path = os.path.join(output_dir, 'category_data_drift_analysis.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"\n시각화 저장 완료: {plot_path}")
    
    # 드리프트 통계 출력
    print("\n" + "="*70)
    print("데이터 드리프트 분석 결과")
    print("="*70)
    
    for cat in target_categories:
        if cat not in category_data:
            continue
        
        data = category_data[cat]
        
        print(f"\n[{cat}]")
        print(f"  - 분석 기간: {data['year_month'].min().strftime('%Y-%m')} ~ {data['year_month'].max().strftime('%Y-%m')}")
        print(f"  - 총 월 수: {len(data)}개월")
        
        # Clickbait 비율 통계
        cb_ratio = data['clickbait_ratio'] * 100
        print(f"  - Clickbait 비율: 평균 {cb_ratio.mean():.1f}%, 표준편차 {cb_ratio.std():.1f}%")
        print(f"  - 최소: {cb_ratio.min():.1f}% ({data.loc[cb_ratio.idxmin(), 'year_month'].strftime('%Y-%m')})")
        print(f"  - 최대: {cb_ratio.max():.1f}% ({data.loc[cb_ratio.idxmax(), 'year_month'].strftime('%Y-%m')})")
        
        # 드리프트 포인트
        drift_count = detect_drift_points(data['count'], threshold=2.5)
        drift_ratio = detect_drift_points(data['clickbait_ratio'], threshold=2.0)
        
        print(f"  - 기사 수 급변 감지: {len(drift_count)}회")
        print(f"  - Clickbait 비율 급변 감지: {len(drift_ratio)}회")
        
        # 연도별 평균 비교 (드리프트 확인)
        cat_df = df[df['category'] == cat]
        yearly_avg = cat_df.groupby('year')['clickbait_label'].mean() * 100
        
        if len(yearly_avg) > 1:
            # 연도간 최대 변화
            yearly_diff = yearly_avg.diff().abs()
            max_diff_year = yearly_diff.idxmax()
            max_diff_val = yearly_diff.max()
            
            print(f"  - 연도간 최대 변화: {max_diff_val:.1f}%p ({int(max_diff_year)-1}→{int(max_diff_year)})")
    
    print("\n완료!")


if __name__ == '__main__':
    main()
