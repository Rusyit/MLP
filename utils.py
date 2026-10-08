import numpy as np
import json
import csv

FEATURE_NAMES = [
    'radius_mean', 'texture_mean', 'perimeter_mean', 'area_mean',
    'smoothness_mean', 'compactness_mean', 'concavity_mean', 'concave_points_mean',
    'symmetry_mean', 'fractal_dimension_mean',
    'radius_se', 'texture_se', 'perimeter_se', 'area_se',
    'smoothness_se', 'compactness_se', 'concavity_se', 'concave_points_se',
    'symmetry_se', 'fractal_dimension_se',
    'radius_worst', 'texture_worst', 'perimeter_worst', 'area_worst',
    'smoothness_worst', 'compactness_worst', 'concavity_worst', 'concave_points_worst',
    'symmetry_worst', 'fractal_dimension_worst'
]


def load_csv(filepath):

    with open(filepath, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        data = [row for row in reader if len(row) >= 2]
    
    headers = ['id', 'diagnosis'] + FEATURE_NAMES
    return headers, data


def save_csv(filepath, headers, data):

    with open(filepath, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(data)


def load_config(filepath='config.json'):

    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def preprocess_data(headers, data):

    X_raw = []
    labels = []
    
    for row in data:
        try:
            label = row[1].strip().upper()
            if label not in ['M', 'B']:
                continue
            
            features = [float(row[i]) for i in range(2, 32)]
            X_raw.append(features)
            labels.append(label)
        except (ValueError, IndexError):
            continue
    
    X = np.array(X_raw, dtype=np.float64)
    
    # стандартизация
    means = np.mean(X, axis=0)
    stds = np.std(X, axis=0)
    stds[stds == 0] = 1
    X_norm = (X - means) / stds
    
    stats = {'means': means.tolist(), 'stds': stds.tolist()}
    
    # кодирвание M - [1, 0], B - [0, 1]
    y = np.zeros((len(labels), 2), dtype=np.float64)
    for i, label in enumerate(labels):
        if label == 'M':
            y[i] = [1.0, 0.0]
        else:
            y[i] = [0.0, 1.0]
    
    return X_norm, y, FEATURE_NAMES, stats


def normalize_with_stats(X, stats):
    means = np.array(stats['means'])
    stds = np.array(stats['stds'])
    return (X - means) / stds