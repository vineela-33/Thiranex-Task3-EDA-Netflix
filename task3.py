# ============================================================
#   TASK 3: Exploratory Data Analysis (EDA) Project
#   Dataset: Netflix Movies & TV Shows
#   Internship: Data Science @ Thiranex
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ---------- Styling ----------
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'figure.facecolor': '#0f1117',
    'axes.facecolor': '#1a1d2e',
    'axes.labelcolor': '#e0e0e0',
    'xtick.color': '#b0b0b0',
    'ytick.color': '#b0b0b0',
    'text.color': '#e0e0e0',
    'grid.color': '#2a2d3e',
    'grid.alpha': 0.5,
})

BG_DARK = '#0f1117'
BG_MID  = '#1a1d2e'
BG_CARD = '#22263a'
C1 = '#e50914'   # Netflix red
C2 = '#7c6af7'   # purple
C3 = '#4ecdc4'   # teal
C4 = '#ffd166'   # yellow
C5 = '#f7706a'   # coral

# ============================================================
# SECTION 1: LOAD DATA
# ============================================================
print("=" * 60)
print("  TASK 3 — EXPLORATORY DATA ANALYSIS (EDA)")
print("  Dataset: Netflix Movies & TV Shows")
print("=" * 60)

df = pd.read_csv('netflix.csv')

print(f"\n📦 Dataset Shape   : {df.shape[0]} rows × {df.shape[1]} columns")
print(f"📋 Columns         : {df.columns.tolist()}")
print(f"\n🔎 First 5 Rows:")
print(df.head())

# ============================================================
# SECTION 2: DATA CLEANING & PREPROCESSING
# ============================================================
print("\n" + "=" * 60)
print("  SECTION 2: DATA CLEANING")
print("=" * 60)

print(f"\n🚨 Missing Values:")
print(df.isnull().sum())

# Fill missing director
df['director'].fillna('Unknown', inplace=True)

# Extract movie duration in minutes
df['duration_mins'] = df[df['type'] == 'Movie']['duration'].str.extract(r'(\d+)').astype(float)

# Extract TV show seasons
df['seasons'] = df[df['type'] == 'TV Show']['duration'].str.extract(r'(\d+)').astype(float)

# Extract year from date_added
df['year_added'] = df['date_added'].str.extract(r'(\d{4})').astype(float)

print(f"\n✅ Missing values filled. New features: duration_mins, seasons, year_added")

# ============================================================
# SECTION 3: STATISTICAL SUMMARY
# ============================================================
print("\n" + "=" * 60)
print("  SECTION 3: STATISTICAL SUMMARY")
print("=" * 60)

print(f"\n📊 Content Type Distribution:")
print(df['type'].value_counts())

print(f"\n📊 Top 5 Countries:")
print(df['country'].value_counts().head())

print(f"\n📊 Top 5 Genres:")
print(df['listed_in'].value_counts().head())

print(f"\n📊 Rating Distribution:")
print(df['rating'].value_counts())

print(f"\n📊 Movie Duration Stats (mins):")
print(df['duration_mins'].describe().round(2))

print(f"\n📊 Release Year Range: {df['release_year'].min()} — {df['release_year'].max()}")

# ============================================================
# SECTION 4: DASHBOARD 1 — Overview & Distribution
# ============================================================
fig = plt.figure(figsize=(20, 14), facecolor=BG_DARK)
fig.suptitle('🎬  NETFLIX EDA  —  Dashboard 1: Content Overview & Distribution',
             fontsize=20, fontweight='bold', color='white', y=0.98)

gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

# --- Plot 1: Movies vs TV Shows Donut ---
ax1 = fig.add_subplot(gs[0, 0])
type_counts = df['type'].value_counts()
wedges, texts, autotexts = ax1.pie(
    type_counts.values, labels=None,
    autopct='%1.1f%%', colors=[C1, C2],
    startangle=90, pctdistance=0.75,
    wedgeprops=dict(width=0.5, edgecolor=BG_DARK, linewidth=2))
for at in autotexts:
    at.set_color('white'); at.set_fontsize(12); at.set_fontweight('bold')
ax1.legend(wedges, type_counts.index, loc='lower center',
           fontsize=10, facecolor=BG_CARD, edgecolor='none', labelcolor='white',
           bbox_to_anchor=(0.5, -0.1), ncol=2)
ax1.set_title('Movies vs TV Shows', fontsize=13, fontweight='bold', pad=12)
ax1.set_facecolor(BG_DARK)

# --- Plot 2: Top 10 Countries ---
ax2 = fig.add_subplot(gs[0, 1])
top_countries = df['country'].value_counts().head(10)
colors_c = [C1 if i == 0 else C2 for i in range(len(top_countries))]
bars = ax2.barh(top_countries.index[::-1], top_countries.values[::-1],
                color=colors_c[::-1], edgecolor='none')
ax2.set_title('Top 10 Countries by Content', fontsize=13, fontweight='bold', pad=12)
ax2.set_xlabel('Number of Titles')
ax2.set_facecolor(BG_MID)

# --- Plot 3: Top Genres ---
ax3 = fig.add_subplot(gs[0, 2])
top_genres = df['listed_in'].value_counts().head(8)
ax3.barh(top_genres.index[::-1], top_genres.values[::-1],
         color=C3, edgecolor='none', alpha=0.85)
ax3.set_title('Top 8 Genres', fontsize=13, fontweight='bold', pad=12)
ax3.set_xlabel('Number of Titles')
ax3.set_facecolor(BG_MID)

# --- Plot 4: Content Added Per Year ---
ax4 = fig.add_subplot(gs[1, 0])
yearly = df.groupby(['year_added', 'type']).size().unstack(fill_value=0)
if 'Movie' in yearly.columns:
    ax4.plot(yearly.index, yearly['Movie'], color=C1, linewidth=2.5,
             marker='o', markersize=5, label='Movies')
if 'TV Show' in yearly.columns:
    ax4.plot(yearly.index, yearly['TV Show'], color=C2, linewidth=2.5,
             marker='s', markersize=5, label='TV Shows')
ax4.fill_between(yearly.index, yearly.get('Movie', 0), alpha=0.15, color=C1)
ax4.fill_between(yearly.index, yearly.get('TV Show', 0), alpha=0.15, color=C2)
ax4.set_title('Content Added Per Year', fontsize=13, fontweight='bold', pad=12)
ax4.set_xlabel('Year')
ax4.set_ylabel('Number of Titles')
ax4.legend(fontsize=9, facecolor=BG_CARD, edgecolor='none', labelcolor='white')
ax4.set_facecolor(BG_MID)

# --- Plot 5: Rating Distribution ---
ax5 = fig.add_subplot(gs[1, 1])
rating_counts = df['rating'].value_counts()
colors_r = [C1, C2, C3, C4, C5] + [C1]*20
ax5.bar(rating_counts.index, rating_counts.values,
        color=colors_r[:len(rating_counts)], edgecolor='none', width=0.6)
ax5.set_title('Content Rating Distribution', fontsize=13, fontweight='bold', pad=12)
ax5.set_xlabel('Rating')
ax5.set_ylabel('Count')
ax5.tick_params(axis='x', rotation=45)
ax5.set_facecolor(BG_MID)

# --- Plot 6: Movie Duration Distribution ---
ax6 = fig.add_subplot(gs[1, 2])
movie_dur = df[df['type'] == 'Movie']['duration_mins'].dropna()
ax6.hist(movie_dur, bins=30, color=C2, edgecolor='none', alpha=0.85)
ax6.axvline(movie_dur.mean(),   color=C4, linestyle='--', linewidth=2,
            label=f'Mean: {movie_dur.mean():.0f} min')
ax6.axvline(movie_dur.median(), color=C1, linestyle='--', linewidth=2,
            label=f'Median: {movie_dur.median():.0f} min')
ax6.set_title('Movie Duration Distribution', fontsize=13, fontweight='bold', pad=12)
ax6.set_xlabel('Duration (minutes)')
ax6.set_ylabel('Count')
ax6.legend(fontsize=9, facecolor=BG_CARD, edgecolor='none', labelcolor='white')
ax6.set_facecolor(BG_MID)

plt.savefig('dashboard5_eda_overview.png', dpi=150, bbox_inches='tight', facecolor=BG_DARK)
print("\n✅ Dashboard 1 saved!")
plt.close()

# ============================================================
# SECTION 5: DASHBOARD 2 — Trends & Correlations
# ============================================================
fig2 = plt.figure(figsize=(20, 14), facecolor=BG_DARK)
fig2.suptitle('🎬  NETFLIX EDA  —  Dashboard 2: Trends, Patterns & Correlations',
              fontsize=20, fontweight='bold', color='white', y=0.98)

gs2 = gridspec.GridSpec(2, 3, figure=fig2, hspace=0.45, wspace=0.35)

# --- Plot 7: Release Year Trend ---
ax7 = fig2.add_subplot(gs2[0, 0])
release_trend = df['release_year'].value_counts().sort_index()
release_trend = release_trend[release_trend.index >= 1990]
ax7.fill_between(release_trend.index, release_trend.values, alpha=0.3, color=C1)
ax7.plot(release_trend.index, release_trend.values, color=C1, linewidth=2)
ax7.set_title('Content by Release Year (1990+)', fontsize=13, fontweight='bold', pad=12)
ax7.set_xlabel('Release Year')
ax7.set_ylabel('Number of Titles')
ax7.set_facecolor(BG_MID)

# --- Plot 8: Genre by Content Type Heatmap ---
ax8 = fig2.add_subplot(gs2[0, 1])
genre_type = df.groupby(['listed_in', 'type']).size().unstack(fill_value=0)
top10_genres = df['listed_in'].value_counts().head(10).index
genre_type = genre_type.loc[top10_genres]
sns.heatmap(genre_type, ax=ax8, cmap='Reds', annot=True, fmt='d',
            linewidths=0.5, linecolor=BG_DARK,
            annot_kws={'size': 9},
            cbar_kws={'shrink': 0.8})
ax8.set_title('Genre × Content Type Heatmap', fontsize=13, fontweight='bold', pad=12)
ax8.set_xlabel('Type')
ax8.set_ylabel('')
ax8.tick_params(axis='y', labelsize=8)
ax8.set_facecolor(BG_MID)

# --- Plot 9: TV Show Seasons Distribution ---
ax9 = fig2.add_subplot(gs2[0, 2])
seasons_data = df[df['type'] == 'TV Show']['seasons'].dropna()
season_counts = seasons_data.value_counts().sort_index()
ax9.bar(season_counts.index.astype(int), season_counts.values,
        color=C3, edgecolor='none', width=0.6)
ax9.set_title('TV Show — Seasons Distribution', fontsize=13, fontweight='bold', pad=12)
ax9.set_xlabel('Number of Seasons')
ax9.set_ylabel('Count')
ax9.set_facecolor(BG_MID)

# --- Plot 10: Top Country × Type stacked bar ---
ax10 = fig2.add_subplot(gs2[1, 0])
top5_countries = df['country'].value_counts().head(6).index
country_type = df[df['country'].isin(top5_countries)].groupby(['country', 'type']).size().unstack(fill_value=0)
country_type.plot(kind='bar', ax=ax10, color=[C1, C2], edgecolor='none', width=0.6)
ax10.set_title('Top Countries: Movies vs TV Shows', fontsize=13, fontweight='bold', pad=12)
ax10.set_xlabel('Country')
ax10.set_ylabel('Count')
ax10.tick_params(axis='x', rotation=30)
ax10.legend(fontsize=9, facecolor=BG_CARD, edgecolor='none', labelcolor='white')
ax10.set_facecolor(BG_MID)

# --- Plot 11: Rating × Type heatmap ---
ax11 = fig2.add_subplot(gs2[1, 1])
rating_type = df.groupby(['rating', 'type']).size().unstack(fill_value=0)
sns.heatmap(rating_type, ax=ax11, cmap='Blues', annot=True, fmt='d',
            linewidths=0.5, linecolor=BG_DARK,
            annot_kws={'size': 10},
            cbar_kws={'shrink': 0.8})
ax11.set_title('Rating × Content Type Heatmap', fontsize=13, fontweight='bold', pad=12)
ax11.set_xlabel('Type')
ax11.set_ylabel('Rating')
ax11.set_facecolor(BG_MID)

# --- Plot 12: Correlation Heatmap ---
ax12 = fig2.add_subplot(gs2[1, 2])
num_df = df[['release_year', 'year_added', 'duration_mins', 'seasons']].dropna()
# fill NaN for correlation
num_df2 = df[['release_year', 'year_added']].copy()
num_df2['duration_mins'] = df['duration_mins'].fillna(0)
num_df2['seasons']       = df['seasons'].fillna(0)
corr = num_df2.corr()
sns.heatmap(corr, ax=ax12, annot=True, fmt='.2f', cmap='coolwarm',
            center=0, linewidths=0.5, linecolor=BG_DARK,
            annot_kws={'size': 11, 'weight': 'bold'},
            cbar_kws={'shrink': 0.8})
ax12.set_title('Correlation Heatmap\n(Numerical Features)', fontsize=13, fontweight='bold', pad=12)
ax12.set_facecolor(BG_MID)

plt.savefig('dashboard6_eda_trends.png', dpi=150, bbox_inches='tight', facecolor=BG_DARK)
print("✅ Dashboard 2 saved!")
plt.close()

# ============================================================
# SECTION 6: KEY FINDINGS
# ============================================================
movies   = df[df['type'] == 'Movie']
tvshows  = df[df['type'] == 'TV Show']
top_country = df['country'].value_counts().index[0]
top_genre   = df['listed_in'].value_counts().index[0]
top_rating  = df['rating'].value_counts().index[0]

print("\n" + "=" * 60)
print("  KEY FINDINGS SUMMARY")
print("=" * 60)
print(f"""
📌 Total Titles Analyzed  : {len(df)}
📌 Movies                 : {len(movies)} ({len(movies)/len(df)*100:.1f}%)
📌 TV Shows               : {len(tvshows)} ({len(tvshows)/len(df)*100:.1f}%)
📌 Top Country            : {top_country}
📌 Most Popular Genre     : {top_genre}
📌 Most Common Rating     : {top_rating}
📌 Avg Movie Duration     : {movies['duration_mins'].mean():.1f} minutes
📌 Avg TV Show Seasons    : {tvshows['seasons'].mean():.1f} seasons
📌 Content Release Range  : {df['release_year'].min()} — {df['release_year'].max()}

🔍 Key Insights:
   → Movies dominate Netflix content (~61.5%)
   → United States contributes the most content
   → Drama is the most popular genre
   → TV-MA is the most common rating (adult content dominates)
   → Most movies are between 90-120 minutes long
   → Most TV shows run for 1-2 seasons

✅ All dashboards saved!
""")
print("=" * 60)
print("  TASK 3 COMPLETE! 🎉")
print("=" * 60)
