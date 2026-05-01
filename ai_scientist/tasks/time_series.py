import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, Optional, List
from dataclasses import dataclass


@dataclass
class TimeSeriesDataset:
    name: str
    train_data: np.ndarray
    test_data: np.ndarray
    train_dates: Optional[pd.DatetimeIndex] = None
    test_dates: Optional[pd.DatetimeIndex] = None
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


def generate_synthetic_data(n_points: int = 200, 
                             seasonality_period: int = 24,
                             trend: float = 0.01,
                             noise_level: float = 0.1,
                             train_ratio: float = 0.8) -> TimeSeriesDataset:
    np.random.seed(42)
    
    t = np.arange(n_points)
    
    seasonal = np.sin(2 * np.pi * t / seasonality_period)
    trend_component = t * trend
    noise = np.random.randn(n_points) * noise_level
    
    data = seasonal + trend_component + noise
    
    train_size = int(n_points * train_ratio)
    train_data = data[:train_size]
    test_data = data[train_size:]
    
    dates = pd.date_range(start='2024-01-01', periods=n_points, freq='H')
    train_dates = dates[:train_size]
    test_dates = dates[train_size:]
    
    return TimeSeriesDataset(
        name="synthetic_seasonal",
        train_data=train_data,
        test_data=test_data,
        train_dates=train_dates,
        test_dates=test_dates,
        metadata={
            "seasonality_period": seasonality_period,
            "trend": trend,
            "noise_level": noise_level,
            "train_ratio": train_ratio
        }
    )


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    
    if len(y_true) != len(y_pred):
        raise ValueError(f"Length mismatch: y_true={len(y_true)}, y_pred={len(y_pred)}")
    
    residuals = y_true - y_pred
    
    mse = np.mean(residuals ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(residuals))
    
    y_mean = np.mean(y_true)
    ss_total = np.sum((y_true - y_mean) ** 2)
    ss_residual = np.sum(residuals ** 2)
    r2 = 1 - (ss_residual / ss_total) if ss_total > 0 else 0.0
    
    mape = np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + 1e-8))) * 100
    
    return {
        "mse": float(mse),
        "rmse": float(rmse),
        "mae": float(mae),
        "r2": float(r2),
        "mape": float(mape)
    }


class MovingAveragePredictor:
    def __init__(self, window: int = 7):
        self.window = window
    
    def fit(self, data: np.ndarray):
        self.data = data.copy()
    
    def predict(self, horizon: int) -> np.ndarray:
        predictions = []
        current_data = list(self.data)
        
        for _ in range(horizon):
            if len(current_data) >= self.window:
                pred = np.mean(current_data[-self.window:])
            else:
                pred = np.mean(current_data)
            predictions.append(pred)
            current_data.append(pred)
        
        return np.array(predictions)


class ExponentialSmoothing:
    def __init__(self, alpha: float = 0.3):
        self.alpha = alpha
        self.level = None
    
    def fit(self, data: np.ndarray):
        self.data = data.copy()
        self.level = data[0]
        
        for i in range(1, len(data)):
            self.level = self.alpha * data[i] + (1 - self.alpha) * self.level
    
    def predict(self, horizon: int) -> np.ndarray:
        return np.full(horizon, self.level)


class HoltExponentialSmoothing:
    def __init__(self, alpha: float = 0.3, beta: float = 0.1):
        self.alpha = alpha
        self.beta = beta
        self.level = None
        self.trend = None
    
    def fit(self, data: np.ndarray):
        self.data = data.copy()
        self.level = data[0]
        self.trend = data[1] - data[0] if len(data) > 1 else 0.0
        
        for i in range(1, len(data)):
            prev_level = self.level
            prev_trend = self.trend
            
            self.level = self.alpha * data[i] + (1 - self.alpha) * (prev_level + prev_trend)
            self.trend = self.beta * (self.level - prev_level) + (1 - self.beta) * prev_trend
    
    def predict(self, horizon: int) -> np.ndarray:
        predictions = []
        for h in range(1, horizon + 1):
            pred = self.level + h * self.trend
            predictions.append(pred)
        return np.array(predictions)


def baseline_ma_prediction(dataset: TimeSeriesDataset, window: int = 7) -> Dict[str, Any]:
    model = MovingAveragePredictor(window=window)
    model.fit(dataset.train_data)
    predictions = model.predict(len(dataset.test_data))
    metrics = calculate_metrics(dataset.test_data, predictions)
    
    return {
        "score": metrics["r2"],
        **metrics,
        "predictions": predictions.tolist(),
        "model": "moving_average",
        "window": window
    }


def baseline_es_prediction(dataset: TimeSeriesDataset, alpha: float = 0.3) -> Dict[str, Any]:
    model = ExponentialSmoothing(alpha=alpha)
    model.fit(dataset.train_data)
    predictions = model.predict(len(dataset.test_data))
    metrics = calculate_metrics(dataset.test_data, predictions)
    
    return {
        "score": metrics["r2"],
        **metrics,
        "predictions": predictions.tolist(),
        "model": "exponential_smoothing",
        "alpha": alpha
    }


def baseline_holt_prediction(dataset: TimeSeriesDataset, alpha: float = 0.3, beta: float = 0.1) -> Dict[str, Any]:
    model = HoltExponentialSmoothing(alpha=alpha, beta=beta)
    model.fit(dataset.train_data)
    predictions = model.predict(len(dataset.test_data))
    metrics = calculate_metrics(dataset.test_data, predictions)
    
    return {
        "score": metrics["r2"],
        **metrics,
        "predictions": predictions.tolist(),
        "model": "holt_exponential_smoothing",
        "alpha": alpha,
        "beta": beta
    }


BENCHMARK_CODE_TEMPLATE = '''
import numpy as np
import pandas as pd
from typing import Dict, Any

def generate_data():
    np.random.seed(42)
    n_points = 200
    t = np.arange(n_points)
    
    seasonal = np.sin(2 * np.pi * t / 24)
    trend = t * 0.01
    noise = np.random.randn(n_points) * 0.1
    
    data = seasonal + trend + noise
    
    train_size = int(n_points * 0.8)
    train_data = data[:train_size]
    test_data = data[train_size:]
    
    return train_data, test_data

def calculate_metrics(y_true, y_pred):
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    
    residuals = y_true - y_pred
    
    mse = np.mean(residuals ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(residuals))
    
    y_mean = np.mean(y_true)
    ss_total = np.sum((y_true - y_mean) ** 2)
    ss_residual = np.sum(residuals ** 2)
    r2 = 1 - (ss_residual / ss_total) if ss_total > 0 else 0.0
    
    return {{
        "mse": float(mse),
        "rmse": float(rmse),
        "mae": float(mae),
        "r2": float(r2)
    }}

class MovingAveragePredictor:
    def __init__(self, window=7):
        self.window = window
    
    def fit(self, data):
        self.data = data.copy()
    
    def predict(self, horizon):
        predictions = []
        current_data = list(self.data)
        
        for _ in range(horizon):
            if len(current_data) >= self.window:
                pred = np.mean(current_data[-self.window:])
            else:
                pred = np.mean(current_data)
            predictions.append(pred)
            current_data.append(pred)
        
        return np.array(predictions)

def run_experiment() -> Dict[str, Any]:
    train_data, test_data = generate_data()
    
    model = MovingAveragePredictor(window=7)
    model.fit(train_data)
    predictions = model.predict(len(test_data))
    
    metrics = calculate_metrics(test_data, predictions)
    
    return {{
        "score": metrics["r2"],
        **metrics
    }}

if __name__ == "__main__":
    result = run_experiment()
    print("Experiment result:", result)
'''


def get_benchmark_code(benchmark_type: str = "moving_average") -> str:
    if benchmark_type == "exponential_smoothing":
        return '''
import numpy as np
import pandas as pd
from typing import Dict, Any

def generate_data():
    np.random.seed(42)
    n_points = 200
    t = np.arange(n_points)
    
    seasonal = np.sin(2 * np.pi * t / 24)
    trend = t * 0.01
    noise = np.random.randn(n_points) * 0.1
    
    data = seasonal + trend + noise
    
    train_size = int(n_points * 0.8)
    train_data = data[:train_size]
    test_data = data[train_size:]
    
    return train_data, test_data

def calculate_metrics(y_true, y_pred):
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    
    residuals = y_true - y_pred
    
    mse = np.mean(residuals ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(residuals))
    
    y_mean = np.mean(y_true)
    ss_total = np.sum((y_true - y_mean) ** 2)
    ss_residual = np.sum(residuals ** 2)
    r2 = 1 - (ss_residual / ss_total) if ss_total > 0 else 0.0
    
    return {
        "mse": float(mse),
        "rmse": float(rmse),
        "mae": float(mae),
        "r2": float(r2)
    }

class ExponentialSmoothing:
    def __init__(self, alpha=0.3):
        self.alpha = alpha
        self.level = None
    
    def fit(self, data):
        self.data = data.copy()
        self.level = data[0]
        
        for i in range(1, len(data)):
            self.level = self.alpha * data[i] + (1 - self.alpha) * self.level
    
    def predict(self, horizon):
        return np.full(horizon, self.level)

def run_experiment() -> Dict[str, Any]:
    train_data, test_data = generate_data()
    
    model = ExponentialSmoothing(alpha=0.3)
    model.fit(train_data)
    predictions = model.predict(len(test_data))
    
    metrics = calculate_metrics(test_data, predictions)
    
    return {
        "score": metrics["r2"],
        **metrics
    }

if __name__ == "__main__":
    result = run_experiment()
    print("Experiment result:", result)
'''
    elif benchmark_type == "holt":
        return '''
import numpy as np
import pandas as pd
from typing import Dict, Any

def generate_data():
    np.random.seed(42)
    n_points = 200
    t = np.arange(n_points)
    
    seasonal = np.sin(2 * np.pi * t / 24)
    trend = t * 0.01
    noise = np.random.randn(n_points) * 0.1
    
    data = seasonal + trend + noise
    
    train_size = int(n_points * 0.8)
    train_data = data[:train_size]
    test_data = data[train_size:]
    
    return train_data, test_data

def calculate_metrics(y_true, y_pred):
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    
    residuals = y_true - y_pred
    
    mse = np.mean(residuals ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(residuals))
    
    y_mean = np.mean(y_true)
    ss_total = np.sum((y_true - y_mean) ** 2)
    ss_residual = np.sum(residuals ** 2)
    r2 = 1 - (ss_residual / ss_total) if ss_total > 0 else 0.0
    
    return {
        "mse": float(mse),
        "rmse": float(rmse),
        "mae": float(mae),
        "r2": float(r2)
    }

class HoltExponentialSmoothing:
    def __init__(self, alpha=0.3, beta=0.1):
        self.alpha = alpha
        self.beta = beta
        self.level = None
        self.trend = None
    
    def fit(self, data):
        self.data = data.copy()
        self.level = data[0]
        self.trend = data[1] - data[0] if len(data) > 1 else 0.0
        
        for i in range(1, len(data)):
            prev_level = self.level
            prev_trend = self.trend
            
            self.level = self.alpha * data[i] + (1 - self.alpha) * (prev_level + prev_trend)
            self.trend = self.beta * (self.level - prev_level) + (1 - self.beta) * prev_trend
    
    def predict(self, horizon):
        predictions = []
        for h in range(1, horizon + 1):
            pred = self.level + h * self.trend
            predictions.append(pred)
        return np.array(predictions)

def run_experiment() -> Dict[str, Any]:
    train_data, test_data = generate_data()
    
    model = HoltExponentialSmoothing(alpha=0.3, beta=0.1)
    model.fit(train_data)
    predictions = model.predict(len(test_data))
    
    metrics = calculate_metrics(test_data, predictions)
    
    return {
        "score": metrics["r2"],
        **metrics
    }

if __name__ == "__main__":
    result = run_experiment()
    print("Experiment result:", result)
'''
    
    return BENCHMARK_CODE_TEMPLATE.strip()
