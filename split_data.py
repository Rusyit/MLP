import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils import load_csv, save_csv, load_config, FEATURE_NAMES


HEADERS = ['id', 'diagnosis'] + FEATURE_NAMES


def stratified_split(data, test_ratio=0.2, seed=42):
    np.random.seed(seed)
    
    diag_idx = 1
    
    class_m = [row for row in data if row[diag_idx].strip().upper() == 'M']
    class_b = [row for row in data if row[diag_idx].strip().upper() == 'B']
    
    print(f"  Злокачественные (M): {len(class_m)}")
    print(f"  Доброкачественные (B): {len(class_b)}")
    
    np.random.shuffle(class_m)
    np.random.shuffle(class_b)
    
    n_test_m = int(len(class_m) * test_ratio)
    n_test_b = int(len(class_b) * test_ratio)
    
    test_data = class_m[:n_test_m] + class_b[:n_test_b]
    train_data = class_m[n_test_m:] + class_b[n_test_b:]
    
    np.random.shuffle(train_data)
    np.random.shuffle(test_data)
    
    return train_data, test_data


def main():
    
    config = load_config('config.json')
    seed = config.get('seed', 42)
    
    input_file = 'data.csv'
    if not os.path.exists(input_file):
        print(f"\nОшибка: файл {input_file} не найден!")
        return
    
    headers, data = load_csv(input_file)
    print(f"\nЗагружено {len(data)} записей из {input_file}")
    print(f"Количество признаков: {len(FEATURE_NAMES)}")
    
    train_data, test_data = stratified_split(data, test_ratio=0.2, seed=seed)
    
    save_csv('train_data.csv', HEADERS, train_data)
    save_csv('test_data.csv', HEADERS, test_data)
    
    print(f"\nФайлы сохранены:")
    print(f"  - train_data.csv ({len(train_data)} записей)")
    print(f"  - test_data.csv  ({len(test_data)} записей)")


if __name__ == '__main__':
    main()