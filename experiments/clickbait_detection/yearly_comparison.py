#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
연도별 Clickbait vs Non-clickbait 분포 시각화
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

# 한글 폰트 설정
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False


def main():
    data_dir = '/data1/home/wngjs9155/workspace/TRAITHON2025/data/clickbait_with_date'
    output_dir = '/data1/home/wngjs9155/workspace/TRAITHON2025/experiments/clickbait_detection'
    
    # 필터링된 데이터 로드
    print("데이터 로드 중...")
    df = pd.read_csv(os.path.join(data_dir, 'clickbait_with_date_filtered.csv'))
    df['extracted_date'] = pd.to_datetime(df['extracted_date'])
    df['year'] = df['extracted_date'].dt.year
    
    print(f"전체 데이터: {len(df):,}개")
    
    # 연도별 Clickbait / Non-clickbait 집계
    yearly_clickbait = df[df['clickbait_label'] == 1].groupby('year').size()
    yearly_non_clickbait = df[df['clickbait_label'] == 0].groupby('year').size()
    
    years = sorted(df['year'].unique())
    clickbait_counts = [yearly_clickbait.get(y, 0) for y in years]
    non_clickbait_counts = [yearly_non_clickbait.get(y, 0) for y in years]
    
    # Figure 생성 (2개 subplot)
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    
    # ========================================
    # 1. 연도별 Clickbait vs Non-clickbait 막대 그래프
    # ========================================
    ax1 = axes[0]
    x = np.arange(len(years))
    width = 0.35
    
    bars1 = ax1.bar(x - width/2, clickbait_counts, width, label='Clickbait', color='coral', alpha=0.8)
    bars2 = ax1.bar(x + width/2, non_clickbait_counts, width, label='Non-clickbait', color='seagreen', alpha=0.8)
    
    ax1.set_xlabel('Year', fontsize=12)
    ax1.set_ylabel('Number of Articles', fontsize=12)
    ax1.set_title('Yearly Distribution: Clickbait vs Non-clickbait', fontsize=14, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels([str(y) for y in years], rotation=45)
    ax1.legend(loc='upper right')
    ax1.grid(axis='y', alpha=0.3)
    
    # 막대 위에 숫자 표시
    for bar in bars1:
        height = bar.get_height()
        ax1.annotate(f'{int(height)}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=8, color='coral')
    
    for bar in bars2:
        height = bar.get_height()
        ax1.annotate(f'{int(height)}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=8, color='seagreen')
    
    # ========================================
    # 2. 연도별 Clickbait 비율 라인 그래프
    # ========================================
    ax2 = axes[1]
    
    total_counts = [clickbait_counts[i] + non_clickbait_counts[i] for i in range(len(years))]
    clickbait_ratio = [clickbait_counts[i] / total_counts[i] * 100 if total_counts[i] > 0 else 0 for i in range(len(years))]
    
    ax2.plot(years, clickbait_ratio, marker='o', linewidth=2, markersize=8, color='steelblue')
    ax2.axhline(y=50, color='red', linestyle='--', alpha=0.5, label='50% baseline')
    ax2.fill_between(years, clickbait_ratio, 50, alpha=0.3, color='steelblue')
    
    ax2.set_xlabel('Year', fontsize=12)
    ax2.set_ylabel('Clickbait Ratio (%)', fontsize=12)
    ax2.set_title('Yearly Clickbait Ratio', fontsize=14, fontweight='bold')
    ax2.set_xticks(years)
    ax2.set_xticklabels([str(y) for y in years], rotation=45)
    ax2.set_ylim(0, 100)
    ax2.legend(loc='upper right')
    ax2.grid(alpha=0.3)
    
    # 포인트에 비율 표시
    for i, (y, ratio) in enumerate(zip(years, clickbait_ratio)):
        ax2.annotate(f'{ratio:.1f}%',
                    xy=(y, ratio),
                    xytext=(0, 10),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    
    # PNG 저장
    plot_path = os.path.join(output_dir, 'yearly_clickbait_comparison.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"\n시각화 저장 완료: {plot_path}")
    
    # 통계 출력
    print("\n" + "="*70)
    print("연도별 Clickbait vs Non-clickbait 통계")
    print("="*70)
    print(f"{'연도':<8} {'Clickbait':>12} {'Non-clickbait':>15} {'전체':>10} {'Clickbait %':>12}")
    print("-"*70)
    
    for i, year in enumerate(years):
        cb = clickbait_counts[i]
        ncb = non_clickbait_counts[i]
        total = cb + ncb
        ratio = cb / total * 100 if total > 0 else 0
        print(f"{year:<8} {cb:>12,} {ncb:>15,} {total:>10,} {ratio:>11.1f}%")
    
    print("-"*70)
    total_cb = sum(clickbait_counts)
    total_ncb = sum(non_clickbait_counts)
    total_all = total_cb + total_ncb
    overall_ratio = total_cb / total_all * 100
    print(f"{'전체':<8} {total_cb:>12,} {total_ncb:>15,} {total_all:>10,} {overall_ratio:>11.1f}%")
    
    print("\n완료!")


if __name__ == '__main__':
    main()
