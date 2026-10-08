import numpy as np
import sys
import os
import csv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mlp import MLP, cross_entropy_loss

def load_test_data(filepath):
    X_raw = []
    labels = []
    
    with open(filepath, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        first_row = True
        
        for row in reader:
            if len(row) < 32:
                continue
            
            if first_row:
                first_row = False
                try:
                    float(row[2])
                except ValueError:
                    continue
            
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
    
    y = np.zeros((len(labels), 2), dtype=np.float64)
    y_labels = np.zeros(len(labels), dtype=np.int32)
    
    for i, label in enumerate(labels):
        if label == 'M':
            y[i] = [1.0, 0.0]
            y_labels[i] = 0
        else:
            y[i] = [0.0, 1.0]
            y_labels[i] = 1
    
    return X, y, y_labels


def main():
    print("Прогноз модели:")
    
    model_path = 'model.json'
    if not os.path.exists(model_path):
        print(f"Ошибка: файл {model_path} не найден!")
        return
    
    model, stats = MLP.load_model(model_path)
    
    test_file = 'test_data.csv'
    if not os.path.exists(test_file):
        print(f"Ошибка: файл {test_file} не найден!")
        return
    
    X_test_raw, y_test, y_test_labels = load_test_data(test_file)
    print(f"Загружено образцов: {X_test_raw.shape[0]}")
    print(f"Количество признаков: {X_test_raw.shape[1]}")
    
    if stats is not None:
        means = np.array(stats['means'])
        stds = np.array(stats['stds'])
        X_test = (X_test_raw - means) / stds
    else:
        X_test = X_test_raw
    
    predictions, probabilities = model.predict(X_test)
    
    true_classes = np.argmax(y_test, axis=1)
    accuracy = np.mean(predictions == true_classes)
    loss = cross_entropy_loss(y_test, probabilities)
    
    tp_m = int(np.sum((predictions == 0) & (true_classes == 0)))
    tp_b = int(np.sum((predictions == 1) & (true_classes == 1)))
    total_m = int(np.sum(true_classes == 0))
    total_b = int(np.sum(true_classes == 1))
    
    print(f"Результаты оценки:")
    print(f"Точность (Accuracy):        {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"Бинарная кросс-энтропия:    {loss:.4f}")
    print(f"Всего образцов:             {len(predictions)}")
    print(f"Правильных предсказаний:    {int(np.sum(predictions == true_classes))}")
    print(f"Ошибок:                     {int(np.sum(predictions != true_classes))}")
    print(f"Класс M (злокач.): {total_m} образцов, верно: {tp_m}")
    print(f"Класс B (доброкач.): {total_b} образцов, верно: {tp_b}")
    
    n_show = min(20, len(predictions))
    print(f"\nПримеры предсказаний (первые {n_show})")
    print(f"{'#':>3} | {'Истина':>7} | {'Предсказ':>8} | {'P(M)':>7} | {'P(B)':>7} | {'Верно':>5}")
    
    class_names = ['M', 'B']
    for i in range(n_show):
        true_label = class_names[true_classes[i]]
        pred_label = class_names[predictions[i]]
        p_m = probabilities[i][0]
        p_b = probabilities[i][1]
        correct = "Да" if predictions[i] == true_classes[i] else "Нет"
        print(f"{i+1:>3} | {true_label:>7} | {pred_label:>8} | {p_m:>7.4f} | {p_b:>7.4f} | {correct:>5}")
    
    print(f"\nМатрица ошибок:")
    print(f"                  Предсказано")
    print(f"                  M (0)    B (1)")
    print(f"Истина M (0)   {tp_m:>6}   {total_m - tp_m:>6}")
    print(f"      B (1)    {total_b - tp_b:>6}   {tp_b:>6}")


if __name__ == '__main__':
    main()