import numpy as np
from typing import Tuple, Optional


def generate_synthetic_data(
    n_samples: int = 100,
    n_features: int = 10,
    true_beta: Optional[np.ndarray] = None,
    noise_std: float = 0.5,
    random_seed: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate synthetic regression data with sparse true coefficients.
    """
    np.random.seed(random_seed)
    
    # Default sparse true coefficients matching the document
    if true_beta is None:
        true_beta = np.array([1.5, -2.0, 0, 0, 3.0, 0, 1.0, 0, 0, -1.5])
    
    # Ensure true_beta has correct length
    if len(true_beta) != n_features:
        raise ValueError(
            f"true_beta length ({len(true_beta)}) must match "
            f"n_features ({n_features})"
        )
    
    # Generate features from standard normal distribution
    X = np.random.randn(n_samples, n_features)
    
    # Generate target with Gaussian noise
    y = np.dot(X, true_beta) + noise_std * np.random.randn(n_samples)
    
    return X, y, true_beta


def standardize_data(
    X: np.ndarray,
    y: np.ndarray,
    with_mean: bool = True,
    with_std: bool = True
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """
    Standardize features and center target variable.
        - Standardization is important for Lasso to treat all features equally
        - Without standardization, features with larger scales dominate
        - The scaler_params can be used to transform new data or inverse transform
    """
    X_standardized = X.copy()
    y_centered = y.copy()
    
    # Store parameters for inverse transformation
    scaler_params = {
        'X_mean': None,
        'X_std': None,
        'y_mean': None
    }
    
    # Standardize features
    if with_mean:
        X_mean = np.mean(X, axis=0)
        X_standardized = X_standardized - X_mean
        scaler_params['X_mean'] = X_mean
    
    if with_std:
        X_std = np.std(X, axis=0)
        # Avoid division by zero
        X_std[X_std == 0] = 1.0
        X_standardized = X_standardized / X_std
        scaler_params['X_std'] = X_std
    
    # Center target
    y_mean = np.mean(y)
    y_centered = y - y_mean
    scaler_params['y_mean'] = y_mean
    
    return X_standardized, y_centered, scaler_params


def inverse_transform_predictions(
    y_pred: np.ndarray,
    scaler_params: dict
) -> np.ndarray:
    """
    Transform predictions back to original scale.
    
    Args:
        y_pred: Predictions on standardized scale
        scaler_params: Scaling parameters from standardize_data
    
    Returns:
        Predictions on original scale
    """
    y_mean = scaler_params.get('y_mean', 0)
    return y_pred + y_mean
