import pandas as pd
import numpy as np

def load_and_clean_data(file_path='Dataset.csv', bucket_level='detailed'):
    """
    Loads Netflix dataset and cleans/consolidates rating categories.
    
    bucket_level:
      'detailed': Consolidates rare ratings into distinct standard rating categories.
      'broad': Maps ratings into age-appropriateness tiers (Kids, Tweens, Teens, Adult, Unrated).
    """
    df = pd.read_csv(file_path)
    
    # Handle string placeholders for missing data
    df.replace(['Not Given', 'not given', 'NAN', 'nan', np.nan], 'Unknown', inplace=True)
    
    # Standardize rating column strings
    df['rating'] = df['rating'].astype(str).str.strip().str.upper()
    
    # Mapping table for consolidation
    if bucket_level == 'detailed':
        rating_map = {
            'TV-MA': 'TV-MA',
            'TV-14': 'TV-14',
            'TV-PG': 'TV-PG',
            'R': 'R',
            'PG-13': 'PG-13',
            'TV-Y7': 'TV-Y7',
            'TV-Y7-FV': 'TV-Y7',
            'TV-Y': 'TV-Y',
            'PG': 'PG',
            'TV-G': 'TV-G',
            'G': 'G',
            'NR': 'NR/UR',
            'UR': 'NR/UR',
            'NOT RATED': 'NR/UR',
            'NC-17': 'R',
            'UNKNOWN': 'NR/UR'
        }
    else: # broad
        rating_map = {
            'TV-Y': 'Kids (All Ages)',
            'TV-G': 'Kids (All Ages)',
            'G': 'Kids (All Ages)',
            'TV-Y7': 'Older Kids (7+)',
            'TV-Y7-FV': 'Older Kids (7+)',
            'TV-PG': 'Older Kids (7+)',
            'PG': 'Older Kids (7+)',
            'TV-14': 'Teens (14+)',
            'PG-13': 'Teens (14+)',
            'TV-MA': 'Mature / Adults (17+)',
            'R': 'Mature / Adults (17+)',
            'NC-17': 'Mature / Adults (17+)',
            'NR': 'Unrated',
            'UR': 'Unrated',
            'NOT RATED': 'Unrated',
            'UNKNOWN': 'Unrated'
        }
        
    df['rating_clean'] = df['rating'].map(lambda r: rating_map.get(r, 'NR/UR' if bucket_level=='detailed' else 'Unrated'))
    
    return df

if __name__ == '__main__':
    df = load_and_clean_data()
    print("Cleaned Ratings Distribution (Detailed):")
    print(df['rating_clean'].value_counts())
