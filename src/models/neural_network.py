"""
Neural Network implementation for credit default prediction
Нейронная сеть для предсказания дефолта по кредиту
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import logging
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, accuracy_score
import joblib

logger = logging.getLogger(__name__)


class CreditDataset(Dataset):
    """PyTorch Dataset для кредитных данных"""
    
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class CreditDefaultNN(nn.Module):
    """
    Нейронная сеть для предсказания дефолта
    
    Архитектура:
    - Input layer (n_features)
    - Hidden layers с BatchNorm и Dropout
    - Output layer (1 neuron с сигмоидой)
    """
    
    def __init__(self, input_dim, hidden_dims=[128, 64, 32], dropout_rate=0.3):
        """
        Args:
            input_dim: Количество входных признаков
            hidden_dims: Список размеров скрытых слоев
            dropout_rate: Вероятность dropout
        """
        super(CreditDefaultNN, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.dropout_rate = dropout_rate
        
        # Создаем слои
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            # Linear layer
            layers.append(nn.Linear(prev_dim, hidden_dim))
            # Batch Normalization
            layers.append(nn.BatchNorm1d(hidden_dim))
            # Activation
            layers.append(nn.ReLU())
            # Dropout
            layers.append(nn.Dropout(dropout_rate))
            prev_dim = hidden_dim
        
        # Output layer
        layers.append(nn.Linear(prev_dim, 1))
        layers.append(nn.Sigmoid())
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        """Forward pass"""
        return self.network(x)


class NeuralNetworkClassifier:
    """
    Wrapper для нейронной сети, совместимый с sklearn API
    """
    
    def __init__(
        self,
        hidden_dims=[128, 64, 32],
        dropout_rate=0.3,
        learning_rate=0.001,
        batch_size=64,
        n_epochs=50,
        device=None
    ):
        """
        Args:
            hidden_dims: Размеры скрытых слоев
            dropout_rate: Dropout rate
            learning_rate: Learning rate
            batch_size: Размер батча
            n_epochs: Количество эпох
            device: 'cuda', 'cpu' или None (автоопределение)
        """
        self.hidden_dims = hidden_dims
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.n_epochs = n_epochs
        
        # Определяем устройство
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        self.model = None
        self.scaler = StandardScaler()
        self.is_fitted = False
        
        logger.info(f"Using device: {self.device}")
    
    def fit(self, X, y, X_val=None, y_val=None, verbose=True):
        """
        Обучение модели
        
        Args:
            X: Training features
            y: Training labels
            X_val: Validation features (optional)
            y_val: Validation labels (optional)
            verbose: Выводить прогресс обучения
        """
        # Масштабирование признаков
        X_scaled = self.scaler.fit_transform(X)
        
        # Создаем модель
        input_dim = X_scaled.shape[1]
        self.model = CreditDefaultNN(
            input_dim=input_dim,
            hidden_dims=self.hidden_dims,
            dropout_rate=self.dropout_rate
        ).to(self.device)
        
        # Создаем DataLoader
        train_dataset = CreditDataset(X_scaled, y)
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True
        )
        
        # Loss и optimizer
        criterion = nn.BCELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        
        # Обучение
        self.model.train()
        for epoch in range(self.n_epochs):
            epoch_loss = 0.0
            
            for batch_X, batch_y in train_loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device).view(-1, 1)
                
                # Forward pass
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                
                # Backward pass
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item()
            
            avg_loss = epoch_loss / len(train_loader)
            
            if verbose and (epoch + 1) % 10 == 0:
                msg = f"Epoch [{epoch+1}/{self.n_epochs}], Loss: {avg_loss:.4f}"
                
                # Валидационные метрики
                if X_val is not None and y_val is not None:
                    val_auc = self.score(X_val, y_val)
                    msg += f", Val AUC: {val_auc:.4f}"
                
                logger.info(msg)
        
        self.is_fitted = True
        logger.info("Training completed!")
        
        return self
    
    def predict_proba(self, X):
        """
        Предсказание вероятностей
        
        Args:
            X: Features
            
        Returns:
            array: Вероятности классов [proba_class_0, proba_class_1]
        """
        if not self.is_fitted:
            raise ValueError("Model is not fitted yet!")
        
        self.model.eval()
        
        X_scaled = self.scaler.transform(X)
        X_tensor = torch.FloatTensor(X_scaled).to(self.device)
        
        with torch.no_grad():
            predictions = self.model(X_tensor).cpu().numpy()
        
        # Возвращаем в формате sklearn: [proba_class_0, proba_class_1]
        proba_class_1 = predictions.flatten()
        proba_class_0 = 1 - proba_class_1
        
        return np.column_stack([proba_class_0, proba_class_1])
    
    def predict(self, X, threshold=0.5):
        """
        Предсказание классов
        
        Args:
            X: Features
            threshold: Порог для классификации
            
        Returns:
            array: Предсказанные классы
        """
        proba = self.predict_proba(X)
        return (proba[:, 1] >= threshold).astype(int)
    
    def score(self, X, y):
        """
        Расчет ROC-AUC score
        
        Args:
            X: Features
            y: True labels
            
        Returns:
            float: ROC-AUC score
        """
        proba = self.predict_proba(X)[:, 1]
        return roc_auc_score(y, proba)
    
    def save(self, filepath):
        """
        Сохранение модели
        
        Args:
            filepath: Путь для сохранения
        """
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        
        state = {
            'model_state_dict': self.model.state_dict(),
            'scaler': self.scaler,
            'hidden_dims': self.hidden_dims,
            'dropout_rate': self.dropout_rate,
            'learning_rate': self.learning_rate,
            'batch_size': self.batch_size,
            'n_epochs': self.n_epochs,
            'input_dim': self.model.input_dim
        }
        
        torch.save(state, filepath)
        logger.info(f"Model saved to {filepath}")
    
    @classmethod
    def load(cls, filepath, device=None):
        """
        Загрузка модели
        
        Args:
            filepath: Путь к модели
            device: Device для загрузки
            
        Returns:
            NeuralNetworkClassifier: Загруженная модель
        """
        state = torch.load(filepath, map_location=device or 'cpu')
        
        # Создаем экземпляр
        classifier = cls(
            hidden_dims=state['hidden_dims'],
            dropout_rate=state['dropout_rate'],
            learning_rate=state['learning_rate'],
            batch_size=state['batch_size'],
            n_epochs=state['n_epochs'],
            device=device
        )
        
        # Восстанавливаем модель
        classifier.model = CreditDefaultNN(
            input_dim=state['input_dim'],
            hidden_dims=state['hidden_dims'],
            dropout_rate=state['dropout_rate']
        ).to(classifier.device)
        
        classifier.model.load_state_dict(state['model_state_dict'])
        classifier.scaler = state['scaler']
        classifier.is_fitted = True
        
        logger.info(f"Model loaded from {filepath}")
        
        return classifier


def train_neural_network(
    X_train, y_train,
    X_val=None, y_val=None,
    hidden_dims=[128, 64, 32],
    dropout_rate=0.3,
    learning_rate=0.001,
    batch_size=64,
    n_epochs=50,
    model_path=None
):
    """
    Удобная функция для обучения нейронной сети
    
    Args:
        X_train, y_train: Training data
        X_val, y_val: Validation data (optional)
        hidden_dims: Hidden layer dimensions
        dropout_rate: Dropout rate
        learning_rate: Learning rate
        batch_size: Batch size
        n_epochs: Number of epochs
        model_path: Path to save model (optional)
        
    Returns:
        NeuralNetworkClassifier: Trained model
    """
    logger.info("="*60)
    logger.info("Training Neural Network")
    logger.info("="*60)
    logger.info(f"Architecture: {hidden_dims}")
    logger.info(f"Training samples: {len(X_train)}")
    
    # Создаем и обучаем модель
    nn_model = NeuralNetworkClassifier(
        hidden_dims=hidden_dims,
        dropout_rate=dropout_rate,
        learning_rate=learning_rate,
        batch_size=batch_size,
        n_epochs=n_epochs
    )
    
    nn_model.fit(X_train, y_train, X_val, y_val, verbose=True)
    
    # Оценка на тренировочных данных
    train_auc = nn_model.score(X_train, y_train)
    logger.info(f"Training ROC-AUC: {train_auc:.4f}")
    
    # Оценка на валидационных данных
    if X_val is not None and y_val is not None:
        val_auc = nn_model.score(X_val, y_val)
        logger.info(f"Validation ROC-AUC: {val_auc:.4f}")
    
    # Сохранение модели
    if model_path:
        nn_model.save(model_path)
    
    logger.info("="*60)
    
    return nn_model
