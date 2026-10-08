import numpy as np
import sys
import os
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mlp import MLP, cross_entropy_loss
from utils import load_csv, load_config, preprocess_data


def load_raw_test_data(filepath):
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
    for i, label in enumerate(labels):
        if label == 'M':
            y[i] = [1.0, 0.0]
        else:
            y[i] = [0.0, 1.0]
    
    return X, y


def plot_learning_curves(history, save_path='learning_curves.png'):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    ax1.plot(epochs, history['train_loss'], 'b-', label='Train Loss', linewidth=2)
    ax1.plot(epochs, history['test_loss'], 'r-', label='Test Loss', linewidth=2)
    ax1.set_xlabel('Эпоха')
    ax1.set_ylabel('Loss (Cross-Entropy)')
    ax1.set_title('Кривая потерь (Loss)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2.plot(epochs, history['train_acc'], 'b-', label='Train Accuracy', linewidth=2)
    ax2.plot(epochs, history['test_acc'], 'r-', label='Test Accuracy', linewidth=2)
    ax2.set_xlabel('Эпоха')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Кривая точности (Accuracy)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0, 1.05)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nГрафики сохранены в {save_path}")


def main():
    print("Обучение МЛП")
    
    config = load_config('config.json')
    layer_sizes = config['layers']
    activations = config['activations']
    lr = config['learning_rate']
    epochs = config['epochs']
    batch_size = config['batch_size']
    seed = config['seed']
    
    print(f"\nАрхитектура сети: {layer_sizes}")
    print(f"Активации: {activations}")
    print(f"Learning rate: {lr}")
    print(f"Epochs: {epochs}")
    print(f"Batch size: {batch_size}")
    print(f"Seed: {seed}")
    
    print("\nЗагрузка данных:")
    headers, train_raw = load_csv('train_data.csv')
    
    X_train, y_train, feature_names, stats = preprocess_data(headers, train_raw)
    print(f"Обучающая выборка: X={X_train.shape}, y={y_train.shape}")
    print(f"Количество признаков: {len(feature_names)}")
    
    X_test_raw, y_test = load_raw_test_data('test_data.csv')
    print(f"Тестовая выборка: X={X_test_raw.shape}, y={y_test.shape}")
    
    means = np.array(stats['means'])
    stds = np.array(stats['stds'])
    X_test = (X_test_raw - means) / stds
    
    np.random.seed(seed)
    model = MLP(
        layer_sizes=layer_sizes,
        activations=activations,
        learning_rate=lr,
        seed=seed
    )
    
    print("\nНачало обучения:")
    print(f"{'Эпоха':>6} | {'Train Loss':>11} | {'Train Acc':>10} | {'Test Loss':>10} | {'Test Acc':>9}")
    
    history = {
        'train_loss': [], 'train_acc': [],
        'test_loss': [], 'test_acc': []
    }
    
    for epoch in range(1, epochs + 1):
        train_loss = model.train_epoch(X_train, y_train, batch_size=batch_size)
        
        train_acc, _ = model.evaluate(X_train, y_train)
        test_acc, test_loss = model.evaluate(X_test, y_test)
        
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['test_loss'].append(test_loss)
        history['test_acc'].append(test_acc)
        
        if epoch % 10 == 0 or epoch == 1 or epoch == epochs:
            print(f"{epoch:>6} | {train_loss:>11.4f} | {train_acc:>10.4f} | {test_loss:>10.4f} | {test_acc:>9.4f}")
    
    plot_learning_curves(history)
    model.save_model('model.json', stats=stats)
    
    print("\nОбучение завершено")
    print(f"Финальная точность на тесте: {history['test_acc'][-1]:.4f}")
    print(f"Финальные потери на тесте:   {history['test_loss'][-1]:.4f}")


if __name__ == '__main__':
    main()