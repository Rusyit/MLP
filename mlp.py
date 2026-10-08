import numpy as np
import json


# функции активации
def relu(z):
    """ReLU: f(z) = max(0, z)"""
    return np.maximum(0, z)


def relu_derivative(z):
    return (z > 0).astype(np.float64)


def softmax(z):
    z_shifted = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(z_shifted)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)

# функция активации
def cross_entropy_loss(y_true, y_pred):
    eps = 1e-15
    y_pred = np.clip(y_pred, eps, 1 - eps)
    N = y_true.shape[0]
    loss = -np.sum(y_true * np.log(y_pred)) / N
    return loss

# класс МЛП
class MLP:
    def __init__(self, layer_sizes, activations, learning_rate=0.01, seed=42):
        np.random.seed(seed)
        
        self.layer_sizes = layer_sizes
        self.activations = activations
        self.learning_rate = learning_rate
        self.num_layers = len(layer_sizes) - 1
        
        self.weights = []
        self.biases = []
        
        for i in range(self.num_layers):
            n_in = layer_sizes[i]
            n_out = layer_sizes[i + 1]
            scale = np.sqrt(2.0 / (n_in + n_out))
            W = np.random.randn(n_in, n_out) * scale
            b = np.zeros((1, n_out))
            
            self.weights.append(W)
            self.biases.append(b)
    
    def _activate(self, z, activation_name):
        if activation_name == 'relu':
            return relu(z)
        elif activation_name == 'softmax':
            return softmax(z)
        else:
            raise ValueError(f"Неизвестная активация: {activation_name}")
    
    def _activate_derivative(self, z, activation_name):
        if activation_name == 'relu':
            return relu_derivative(z)
        elif activation_name == 'softmax':
            return None
        else:
            raise ValueError(f"Неизвестная активация: {activation_name}")
    
    def forward(self, X):
        self.z_cache = []
        self.a_cache = [X]
        
        a = X
        for i in range(self.num_layers):
            z = a @ self.weights[i] + self.biases[i]
            self.z_cache.append(z)
            a = self._activate(z, self.activations[i])
            self.a_cache.append(a)
        
        return a
    
    def backward(self, y_true, y_pred):
        N = y_true.shape[0]
        
        self.dW = [None] * self.num_layers
        self.db = [None] * self.num_layers
        
        dz = y_pred - y_true
        self.dW[-1] = (self.a_cache[-2].T @ dz) / N
        self.db[-1] = np.sum(dz, axis=0, keepdims=True) / N
        
        for i in range(self.num_layers - 2, -1, -1):
            dz = dz @ self.weights[i + 1].T
            dz = dz * self._activate_derivative(self.z_cache[i], self.activations[i])
            self.dW[i] = (self.a_cache[i].T @ dz) / N
            self.db[i] = np.sum(dz, axis=0, keepdims=True) / N
    
    def update_weights(self):
        for i in range(self.num_layers):
            self.weights[i] -= self.learning_rate * self.dW[i]
            self.biases[i] -= self.learning_rate * self.db[i]
    
    def train_epoch(self, X, y, batch_size=32):
        N = X.shape[0]
        indices = np.random.permutation(N)
        total_loss = 0
        num_batches = 0
        
        for start in range(0, N, batch_size):
            end = min(start + batch_size, N)
            batch_idx = indices[start:end]
            
            X_batch = X[batch_idx]
            y_batch = y[batch_idx]
            
            y_pred = self.forward(X_batch)
            loss = cross_entropy_loss(y_batch, y_pred)
            total_loss += loss
            
            self.backward(y_batch, y_pred)
            self.update_weights()
            
            num_batches += 1
        
        return total_loss / num_batches
    
    def predict(self, X):
        probabilities = self.forward(X)
        predictions = np.argmax(probabilities, axis=1)
        return predictions, probabilities
    
    def evaluate(self, X, y):
        predictions, probabilities = self.predict(X)
        true_classes = np.argmax(y, axis=1)
        accuracy = np.mean(predictions == true_classes)
        loss = cross_entropy_loss(y, probabilities)
        return accuracy, loss
    
    def save_model(self, filepath, stats=None):
        model_data = {
            'layer_sizes': self.layer_sizes,
            'activations': self.activations,
            'learning_rate': self.learning_rate,
            'weights': [w.tolist() for w in self.weights],
            'biases': [b.tolist() for b in self.biases],
            'stats': stats
        }
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(model_data, f, indent=2)
        print(f"Модель сохранена в {filepath}")
    
    @classmethod
    def load_model(cls, filepath):
        with open(filepath, 'r', encoding='utf-8') as f:
            model_data = json.load(f)
        
        model = cls(
            layer_sizes=model_data['layer_sizes'],
            activations=model_data['activations'],
            learning_rate=model_data['learning_rate']
        )
        
        model.weights = [np.array(w) for w in model_data['weights']]
        model.biases = [np.array(b) for b in model_data['biases']]
        
        return model, model_data.get('stats')