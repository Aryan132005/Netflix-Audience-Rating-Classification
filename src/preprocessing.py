import re
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, MultiLabelBinarizer, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

def parse_duration(duration_str):
    """
    Extracts numeric duration value and boolean unit type (1 for Seasons, 0 for Minutes).
    """
    if pd.isna(duration_str) or str(duration_str).strip() == '':
        return 0, 0
    
    val_match = re.search(r'\d+', str(duration_str))
    val = int(val_match.group()) if val_match else 0
    
    is_seasons = 1 if 'season' in str(duration_str).lower() else 0
    return val, is_seasons

class NetflixFeatureEngineer:
    def __init__(self, top_n_countries=15, tfidf_features=30):
        self.top_n_countries = top_n_countries
        self.tfidf_features = tfidf_features
        self.mlb = MultiLabelBinarizer()
        self.label_encoder = LabelEncoder()
        self.tfidf = TfidfVectorizer(max_features=100, stop_words='english')
        self.svd = TruncatedSVD(n_components=self.tfidf_features, random_state=42)
        self.scaler = StandardScaler()
        self.top_countries = []
        self.genre_classes = []

    def fit_transform(self, df):
        """
        Fits transformers on raw dataframe and transforms features into engineered ML matrix X, y.
        """
        df = df.copy()
        
        # 1. Target Encoding
        y = self.label_encoder.fit_transform(df['rating_clean'])
        
        # 2. Type Feature (Movie vs TV Show)
        is_movie = (df['type'].str.strip().str.lower() == 'movie').astype(int).values.reshape(-1, 1)
        
        # 3. Release Year & Age Features
        release_year = df['release_year'].values.reshape(-1, 1)
        decade_released = (df['release_year'] // 10 * 10).values.reshape(-1, 1)
        content_age = (2021 - df['release_year']).values.reshape(-1, 1)
        
        # 4. Duration Parsing
        durations = df['duration'].apply(parse_duration)
        duration_val = np.array([d[0] for d in durations]).reshape(-1, 1)
        is_tv_series = np.array([d[1] for d in durations]).reshape(-1, 1)
        
        # 5. Feature Counts
        genre_list = df['listed_in'].apply(lambda x: [g.strip() for g in str(x).split(',') if g.strip()])
        genre_count = genre_list.apply(len).values.reshape(-1, 1)
        
        country_list = df['country'].apply(lambda x: [c.strip() for c in str(x).split(',') if c.strip() and c.strip() != 'Unknown'])
        country_count = country_list.apply(len).values.reshape(-1, 1)
        
        director_list = df['director'].apply(lambda x: [d.strip() for d in str(x).split(',') if d.strip() and d.strip() != 'Unknown'])
        director_count = director_list.apply(len).values.reshape(-1, 1)
        
        # 6. Multi-label Genre Binarization
        genre_bin = self.mlb.fit_transform(genre_list)
        self.genre_classes = self.mlb.classes_
        
        # 7. Country Encoding (Top N countries one-hot + Other)
        all_countries = [c for sublist in country_list for c in sublist]
        self.top_countries = pd.Series(all_countries).value_counts().head(self.top_n_countries).index.tolist()
        
        country_matrix = np.zeros((len(df), len(self.top_countries)))
        for idx, clist in enumerate(country_list):
            for c in clist:
                if c in self.top_countries:
                    c_idx = self.top_countries.index(c)
                    country_matrix[idx, c_idx] = 1
                    
        # 8. Text Features from Title & Director (TF-IDF SVD)
        text_corpus = (df['title'].astype(str) + " " + df['director'].astype(str) + " " + df['listed_in'].astype(str))
        tfidf_mat = self.tfidf.fit_transform(text_corpus)
        text_svd_features = self.svd.fit_transform(tfidf_mat)
        
        # Assemble Feature Matrix X
        dense_numerical = np.hstack([
            is_movie, release_year, decade_released, content_age,
            duration_val, is_tv_series, genre_count, country_count, director_count
        ])
        
        X_raw = np.hstack([
            dense_numerical, genre_bin, country_matrix, text_svd_features
        ])
        
        X_scaled = self.scaler.fit_transform(X_raw)
        
        feature_names = [
            'is_movie', 'release_year', 'decade_released', 'content_age',
            'duration_val', 'is_tv_series', 'genre_count', 'country_count', 'director_count'
        ] + [f'genre_{g}' for g in self.genre_classes] + [f'country_{c}' for c in self.top_countries] + [f'text_comp_{i}' for i in range(self.tfidf_features)]
        
        return X_scaled, y, feature_names

    def transform_single(self, input_dict):
        """
        Transforms a single row dictionary (used for real-time Web UI inference).
        input_dict keys: type, title, director, release_year, duration, listed_in, country
        """
        # Type
        is_movie = 1 if str(input_dict.get('type', '')).lower() == 'movie' else 0
        
        # Release year
        ry = int(input_dict.get('release_year', 2021))
        decade = (ry // 10) * 10
        age = 2021 - ry
        
        # Duration
        dur_val, is_tv_series = parse_duration(input_dict.get('duration', '90 min'))
        
        # Genre List
        genres = [g.strip() for g in str(input_dict.get('listed_in', '')).split(',') if g.strip()]
        g_count = len(genres)
        
        # Country
        countries = [c.strip() for c in str(input_dict.get('country', '')).split(',') if c.strip()]
        c_count = len(countries)
        
        # Director
        directors = [d.strip() for d in str(input_dict.get('director', '')).split(',') if d.strip()]
        d_count = len(directors)
        
        # Genre Bin
        genre_bin = np.zeros(len(self.genre_classes))
        for g in genres:
            if g in self.genre_classes:
                idx = np.where(self.genre_classes == g)[0][0]
                genre_bin[idx] = 1
                
        # Country Bin
        country_bin = np.zeros(len(self.top_countries))
        for c in countries:
            if c in self.top_countries:
                idx = self.top_countries.index(c)
                country_bin[idx] = 1
                
        # Text SVD
        text_str = str(input_dict.get('title', '')) + " " + str(input_dict.get('director', '')) + " " + str(input_dict.get('listed_in', ''))
        tfidf_mat = self.tfidf.transform([text_str])
        text_svd = self.svd.transform(tfidf_mat)[0]
        
        dense = [is_movie, ry, decade, age, dur_val, is_tv_series, g_count, c_count, d_count]
        combined = np.hstack([dense, genre_bin, country_bin, text_svd]).reshape(1, -1)
        
        return self.scaler.transform(combined)

if __name__ == '__main__':
    from data_loader import load_and_clean_data
    df = load_and_clean_data()
    fe = NetflixFeatureEngineer()
    X, y, f_names = fe.fit_transform(df)
    print(f"Engineered Matrix X shape: {X.shape}, y shape: {y.shape}")
    print(f"Total Features: {len(f_names)}")
