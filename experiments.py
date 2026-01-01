"""
Experimental Framework for Comparing Regularization Methods

This module provides functions for running experiments, calculating metrics,
and comparing Lasso, Ridge, and OLS regression.
"""

import numpy as np
from typing import Dict, List, Tuple
from lasso_regression import (
    lasso_coordinate_descent,
    ridge_regression,
    ordinary_least_squares,
    predict
)


def calculate_mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate Mean Squared Error.
    
    MSE = (1/n) * sum((y_true - y_pred)^2)
    
    Args:
        y_true: True target values
        y_pred: Predicted target values
    
    Returns:
        Mean squared error
    """
    return np.mean((y_true - y_pred) ** 2)


def calculate_sparsity(beta: np.ndarray, threshold: float = 1e-5) -> int:
    """
    Calculate number of zero coefficients (sparsity).
    
    Args:
        beta: Coefficient vector
        threshold: Threshold below which coefficients are considered zero
    
    Returns:
        Number of coefficients with absolute value below threshold
    """
    return np.sum(np.abs(beta) < threshold)


def format_beta(beta: np.ndarray, decimals: int = 4) -> str:
    """
    Format coefficient vector for display.
    
    Args:
        beta: Coefficient vector
        decimals: Number of decimal places
    
    Returns:
        Formatted string representation
    """
    formatted = [f"{b:.{decimals}f}" for b in beta]
    return "[" + ", ".join(formatted) + "]"


def run_comparison_experiment(
    X: np.ndarray,
    y: np.ndarray,
    alphas: List[float],
    true_beta: np.ndarray = None,
    verbose: bool = True
) -> Dict[str, Dict[float, Dict[str, any]]]:
    """
    Run comparison experiment across multiple alpha values.
    
    Compares Lasso, Ridge, and OLS regression for different regularization
    strengths (alpha values).
    
    Args:
        X: Feature matrix of shape (n_samples, n_features)
        y: Target vector of shape (n_samples,)
        alphas: List of regularization parameters to test
        true_beta: True coefficient vector (for display purposes)
        verbose: Whether to print results
    
    Returns:
        Dictionary containing results for each method and alpha value:
        {
            'lasso': {alpha: {'beta': ..., 'mse': ..., 'sparsity': ...}},
            'ridge': {alpha: {'beta': ..., 'mse': ..., 'sparsity': ...}},
            'ols': {'beta': ..., 'mse': ..., 'sparsity': ...}
        }
    
    Examples:
        >>> from data_utils import generate_synthetic_data
        >>> X, y, true_beta = generate_synthetic_data()
        >>> results = run_comparison_experiment(X, y, [0.01, 0.1, 0.5, 1.0], true_beta)
    """
    results = {
        'lasso': {},
        'ridge': {},
        'ols': {}
    }
    
    # Print header
    if verbose and true_beta is not None:
        print("=" * 80)
        print("LASSO REGRESSION EXPERIMENT RESULTS")
        print("=" * 80)
        print(f"\nTrue beta: {format_beta(true_beta)}\n")
    
    # Run OLS (baseline)
    beta_ols = ordinary_least_squares(X, y)
    y_pred_ols = predict(X, beta_ols)
    mse_ols = calculate_mse(y, y_pred_ols)
    sparsity_ols = calculate_sparsity(beta_ols)
    
    results['ols'] = {
        'beta': beta_ols,
        'mse': mse_ols,
        'sparsity': sparsity_ols
    }
    
    if verbose:
        print("OLS (Ordinary Least Squares)")
        print("-" * 80)
        print(f"Beta: {format_beta(beta_ols)}")
        print(f"MSE: {mse_ols:.4f}")
        print(f"Sparsity: {sparsity_ols}")
        print()
    
    # Run experiments for each alpha
    for alpha in alphas:
        # Lasso
        beta_lasso = lasso_coordinate_descent(X, y, alpha)
        y_pred_lasso = predict(X, beta_lasso)
        mse_lasso = calculate_mse(y, y_pred_lasso)
        sparsity_lasso = calculate_sparsity(beta_lasso)
        
        results['lasso'][alpha] = {
            'beta': beta_lasso,
            'mse': mse_lasso,
            'sparsity': sparsity_lasso
        }
        
        # Ridge
        beta_ridge = ridge_regression(X, y, alpha)
        y_pred_ridge = predict(X, beta_ridge)
        mse_ridge = calculate_mse(y, y_pred_ridge)
        sparsity_ridge = calculate_sparsity(beta_ridge)
        
        results['ridge'][alpha] = {
            'beta': beta_ridge,
            'mse': mse_ridge,
            'sparsity': sparsity_ridge
        }
        
        if verbose:
            print(f"Alpha = {alpha}")
            print("-" * 80)
            print(f"Lasso Beta: {format_beta(beta_lasso)}")
            print(f"MSE: {mse_lasso:.4f}")
            print(f"Sparsity: {sparsity_lasso}")
            print()
            print(f"Ridge Beta: {format_beta(beta_ridge)}")
            print(f"MSE: {mse_ridge:.4f}")
            print(f"Sparsity: {sparsity_ridge}")
            print()
    
    if verbose:
        print("=" * 80)
    
    return results


def extract_coefficient_paths(
    X: np.ndarray,
    y: np.ndarray,
    alphas: np.ndarray,
    method: str = 'lasso'
) -> np.ndarray:
    """
    Extract coefficient paths across different alpha values.
    
    Args:
        X: Feature matrix
        y: Target vector
        alphas: Array of alpha values
        method: 'lasso' or 'ridge'
    
    Returns:
        Coefficient matrix of shape (n_alphas, n_features)
    """
    n_features = X.shape[1]
    n_alphas = len(alphas)
    coefs = np.zeros((n_alphas, n_features))
    
    for i, alpha in enumerate(alphas):
        if method == 'lasso':
            coefs[i] = lasso_coordinate_descent(X, y, alpha)
        elif method == 'ridge':
            coefs[i] = ridge_regression(X, y, alpha)
        else:
            raise ValueError(f"Unknown method: {method}")
    
    return coefs
