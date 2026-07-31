import os
import sys

# Ensure src module path is accessible for joblib unpickling
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
sys.path.append(os.path.dirname(__file__))

import json
import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

MODEL_PATH = os.path.join('models', 'netflix_rating_model.pkl')
PREPROCESSOR_PATH = os.path.join('models', 'preprocessor.pkl')
METRICS_PATH = os.path.join('models', 'metrics.json')

# Global cached assets
model = None
preprocessor = None
metrics = {}

def load_assets():
    global model, preprocessor, metrics
    if os.path.exists(MODEL_PATH) and os.path.exists(PREPROCESSOR_PATH):
        model = joblib.load(MODEL_PATH)
        preprocessor = joblib.load(PREPROCESSOR_PATH)
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, 'r') as f:
            metrics = json.load(f)

# Descriptions for audience rating categories
RATING_DESCRIPTIONS = {
    'TV-MA': 'Mature Audience Only. Unsuitable for children under 17 (may contain violence, sexual content, coarse language).',
    'TV-14': 'Parents Strongly Cautioned. Intended for audiences 14 and older.',
    'TV-PG': 'Parental Guidance Suggested. May contain material parents find unsuitable for younger children.',
    'R': 'Restricted. Requires accompanying parent or adult guardian for under 17.',
    'PG-13': 'Parents Strongly Cautioned. Some material may be inappropriate for children under 13.',
    'TV-Y7': 'Directed to Children 7+. Suitable for children with basic developmental skills.',
    'TV-Y': 'Directed to All Children. Designed to be appropriate for all ages.',
    'PG': 'Parental Guidance Suggested. Some material may not be suitable for children.',
    'TV-G': 'General Audience. Suitable for all age groups with little or no violence/language.',
    'G': 'General Audience. Nothing in content to offend parents for young children.',
    'NR/UR': 'Not Rated / Unrated. Content has not been officially rated by TV/MPAA board.'
}

RATING_COLORS = {
    'TV-MA': '#e74c3c',
    'R': '#c0392b',
    'TV-14': '#e67e22',
    'PG-13': '#f39c12',
    'TV-PG': '#f1c40f',
    'PG': '#2ecc71',
    'TV-G': '#27ae60',
    'G': '#1abc9c',
    'TV-Y7': '#3498db',
    'TV-Y': '#9b59b6',
    'NR/UR': '#95a5a6'
}

@app.route('/')
def index():
    load_assets()
    return render_template('index.html', metrics=metrics, rating_descs=RATING_DESCRIPTIONS)

@app.route('/api/metrics', methods=['GET'])
def get_metrics():
    load_assets()
    return jsonify(metrics)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        load_assets()
        if model is None or preprocessor is None:
            return jsonify({'error': 'ML Model pipeline is not loaded yet. Please run training first.'}), 500
        
        data = request.get_json()
        if not data:
            return jsonify({'error': 'Invalid JSON request payload'}), 400
            
        # Transform single item feature input
        X_vec = preprocessor.transform_single(data)
        
        # Predict class and probabilities
        pred_label_idx = model.predict(X_vec)[0]
        pred_rating = preprocessor.label_encoder.inverse_transform([pred_label_idx])[0]
        
        probabilities = {}
        if hasattr(model, 'predict_proba'):
            probs = model.predict_proba(X_vec)[0]
            classes = preprocessor.label_encoder.classes_
            for idx, c in enumerate(classes):
                probabilities[c] = round(float(probs[idx]) * 100, 2)
            # Sort descending
            probabilities = dict(sorted(probabilities.items(), key=lambda item: item[1], reverse=True))
            confidence = probabilities[pred_rating]
        else:
            confidence = 100.0
            probabilities[pred_rating] = 100.0
            
        return jsonify({
            'success': True,
            'prediction': pred_rating,
            'confidence': confidence,
            'description': RATING_DESCRIPTIONS.get(pred_rating, 'Audience rating category'),
            'color': RATING_COLORS.get(pred_rating, '#E50914'),
            'probabilities': probabilities,
            'input': data
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    load_assets()
    app.run(host='0.0.0.0', port=5000, debug=True)
