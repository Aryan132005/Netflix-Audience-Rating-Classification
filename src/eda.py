import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from data_loader import load_and_clean_data

# Set styling for plots
plt.style.use('seaborn-v0_8-darkgrid' if 'seaborn-v0_8-darkgrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = 'Helvetica, Arial, sans-serif'
plt.rcParams['axes.edgecolor'] = '#444'
plt.rcParams['axes.linewidth'] = 1.2

OUTPUT_DIR = os.path.join('static', 'images')
os.makedirs(OUTPUT_DIR, exist_ok=True)

def generate_eda_plots(df):
    """
    Generates and saves exploratory data visualization charts.
    """
    # 1. Rating Category Distribution Chart
    plt.figure(figsize=(10, 5))
    rating_counts = df['rating_clean'].value_counts()
    
    ax = sns.barplot(x=rating_counts.index, y=rating_counts.values, hue=rating_counts.index, palette='viridis', legend=False)
    plt.title('Netflix Content Rating Category Distribution', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Rating Category', fontsize=12, fontweight='bold')
    plt.ylabel('Count of Content', fontsize=12, fontweight='bold')
    plt.xticks(rotation=30)
    
    # Add count annotations on bars
    for p in ax.patches:
        ax.annotate(f'{int(p.get_height())}', 
                    (p.get_x() + p.get_width() / 2., p.get_height()), 
                    ha='center', va='center', xytext=(0, 5), textcoords='offset points', fontsize=9, fontweight='bold')
                    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'rating_distribution.png'), dpi=300)
    plt.close()

    # 2. Rating Breakdown by Content Type (Movie vs TV Show)
    plt.figure(figsize=(11, 5))
    cross_type = pd.crosstab(df['rating_clean'], df['type'])
    cross_type.plot(kind='bar', stacked=False, color=['#E50914', '#221F1F'], figsize=(11, 5))
    plt.title('Rating Category Distribution by Content Type (Movie vs TV Show)', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Rating Category', fontsize=12, fontweight='bold')
    plt.ylabel('Count', fontsize=12, fontweight='bold')
    plt.xticks(rotation=30)
    plt.legend(title='Content Type', frameon=True)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'rating_by_type.png'), dpi=300)
    plt.close()

    # 3. Top Genres by Rating (Cross-tabulation Heatmap)
    df_genres = df.copy()
    df_genres['genre_list'] = df_genres['listed_in'].apply(lambda x: [g.strip() for g in str(x).split(',')])
    df_exploded = df_genres.explode('genre_list').reset_index(drop=True)
    
    top_genres = df_exploded['genre_list'].value_counts().head(12).index
    df_top_g = df_exploded[df_exploded['genre_list'].isin(top_genres)].reset_index(drop=True)
    
    cross_genre = pd.crosstab(df_top_g['genre_list'], df_top_g['rating_clean'], normalize='index') * 100
    
    plt.figure(figsize=(12, 7))
    sns.heatmap(cross_genre, annot=True, fmt='.1f', cmap='YlGnBu', cbar_kws={'label': 'Percentage (%)'})
    plt.title('Genre vs Target Audience Rating Category (%)', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Audience Rating', fontsize=12, fontweight='bold')
    plt.ylabel('Genre', fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'rating_by_genre.png'), dpi=300)
    plt.close()
    
    # 4. Release Year Trend by Rating
    plt.figure(figsize=(11, 5))
    df_recent = df[df['release_year'] >= 2000].reset_index(drop=True)
    top_ratings = df_recent['rating_clean'].value_counts().head(5).index
    sns.kdeplot(data=df_recent[df_recent['rating_clean'].isin(top_ratings)], 
                x='release_year', hue='rating_clean', common_norm=False, palette='crest', lw=2)
    plt.title('Release Year Density by Top Rating Categories (2000 - 2021)', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Release Year', fontsize=12, fontweight='bold')
    plt.ylabel('Density', fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'rating_by_year.png'), dpi=300)
    plt.close()
    
    print(f"EDA Plots successfully saved to {OUTPUT_DIR}/")

if __name__ == '__main__':
    df = load_and_clean_data()
    generate_eda_plots(df)
