"""
Lasso Regression Implementation using Coordinate Descent

This module implements Lasso (L1 regularization), Ridge (L2 regularization),
and Ordinary Least Squares (OLS) regression for comparison and analysis.

The Lasso implementation uses coordinate descent algorithm with soft-thresholding,
which is efficient for high-dimensional problems and enables automatic feature selection.

References:
    - Tibshirani, R. (1996). Regression Shrinkage and Selection via the Lasso.
      Journal of the Royal Statistical Society.
"""

import numpy as np
from typing import Tuple


def soft_threshold(rho: float, alpha: float) -> float:
    """
    Apply soft-thresholding operator for L1 regularization.
    
    The soft-thresholding operator is defined as:
        S(rho, alpha) = sign(rho) * max(|rho| - alpha, 0)
    
    This is equivalent to:
        - rho + alpha,  if rho < -alpha
        - 0,            if -alpha <= rho <= alpha
        - rho - alpha,  if rho > alpha
    
    Args:
        rho: Input value to threshold
        alpha: Regularization parameter (threshold level)
    
    Returns:
        Soft-thresholded value
    
    Examples:
        >>> soft_threshold(2.0, 0.5)
        1.5
        >>> soft_threshold(-2.0, 0.5)
        -1.5
        >>> soft_threshold(0.3, 0.5)
        0.0
    """
    if rho < -alpha:
        return rho + alpha
    elif rho > alpha:
        return rho - alpha
    else:
        return 0.0


def lasso_coordinate_descent(
    X: np.ndarray,
    y: np.ndarray,
    alpha: float,
    max_iter: int = 1000,
    tol: float = 1e-4
) -> np.ndarray:
    """
    Fit Lasso regression using coordinate descent algorithm.
    
    Lasso minimizes the objective function:
        (1/2n) * ||y - X*beta||^2 + alpha * ||beta||_1
    
    where ||beta||_1 is the L1 norm (sum of absolute values).
    
    The coordinate descent algorithm iteratively updates each coefficient
    while holding others fixed, using the soft-thresholding operator.
    
    Args:
        X: Feature matrix of shape (n_samples, n_features)
        y: Target vector of shape (n_samples,)
        alpha: L1 regularization parameter (controls sparsity)
        max_iter: Maximum number of iterations
        tol: Convergence tolerance for coefficient changes
    
    Returns:
        Coefficient vector of shape (n_features,)
    
    Notes:
        - Assumes data is centered (mean = 0) for simplicity
        - For real applications, standardize X and center y before fitting
        - Higher alpha leads to more sparsity (more zero coefficients)
    
    Examples:
        >>> X = np.random.randn(100, 10)
        >>> y = X @ np.array([1, -2, 0, 0, 3, 0, 1, 0, 0, -1.5]) + 0.1 * np.random.randn(100)
        >>> beta = lasso_coordinate_descent(X, y, alpha=0.1)
        >>> print(f"Number of non-zero coefficients: {np.sum(np.abs(beta) > 1e-5)}")
    """
    n, p = X.shape
    beta = np.zeros(p)
    
    for iteration in range(max_iter):
        beta_old = beta.copy()
        
        # Update each coefficient sequentially
        for j in range(p):
            # Extract j-th feature column
            Xj = X[:, j]
            
            # Compute residual excluding j-th feature contribution
            residual = y - X @ beta + beta[j] * Xj
            
            # Compute correlation between feature and residual
            rho = np.dot(Xj, residual)
            
            # Apply soft-thresholding
            beta[j] = soft_threshold(rho / n, alpha)
            
            # Normalize by feature variance
            norm_Xj_sq = np.dot(Xj, Xj) / n
            if norm_Xj_sq != 0:
                beta[j] /= norm_Xj_sq
        
        # Check convergence
        if np.linalg.norm(beta - beta_old) < tol:
            break
    
    return beta


def ridge_regression(
    X: np.ndarray,
    y: np.ndarray,
    alpha: float
) -> np.ndarray:
    """
    Fit Ridge regression using closed-form solution.
    
    Ridge minimizes the objective function:
        ||y - X*beta||^2 + alpha * ||beta||^2
    
    where ||beta||^2 is the L2 norm (sum of squared values).
    
    The closed-form solution is:
        beta = (X^T X + alpha * I)^(-1) X^T y
    
    Args:
        X: Feature matrix of shape (n_samples, n_features)
        y: Target vector of shape (n_samples,)
        alpha: L2 regularization parameter (controls shrinkage)
    
    Returns:
        Coefficient vector of shape (n_features,)
    
    Notes:
        - Ridge shrinks coefficients but doesn't set them to zero
        - Useful when many features contribute small effects
        - More stable than Lasso with correlated features
    
    Examples:
        >>> X = np.random.randn(100, 10)
        >>> y = X @ np.ones(10) + 0.1 * np.random.randn(100)
        >>> beta = ridge_regression(X, y, alpha=1.0)
        >>> print(f"All coefficients non-zero: {np.all(np.abs(beta) > 1e-10)}")
    """
    p = X.shape[1]
    I = np.eye(p)
    
    # Closed-form solution: (X^T X + alpha * I)^(-1) X^T y
    beta = np.linalg.inv(X.T @ X + alpha * I) @ X.T @ y
    
    return beta


def ordinary_least_squares(
    X: np.ndarray,
    y: np.ndarray
) -> np.ndarray:
    """
    Fit Ordinary Least Squares (OLS) regression.
    
    OLS minimizes the residual sum of squares:
        ||y - X*beta||^2
    
    without any regularization penalty.
    
    The closed-form solution is:
        beta = (X^T X)^(-1) X^T y
    
    Args:
        X: Feature matrix of shape (n_samples, n_features)
        y: Target vector of shape (n_samples,)
    
    Returns:
        Coefficient vector of shape (n_features,)
    
    Notes:
        - Provides unbiased estimates but prone to overfitting
        - Equivalent to Ridge with alpha=0
        - May have high variance in high-dimensional settings
    
    Examples:
        >>> X = np.random.randn(100, 5)
        >>> true_beta = np.array([1, -2, 0.5, 0, 3])
        >>> y = X @ true_beta + 0.1 * np.random.randn(100)
        >>> beta = ordinary_least_squares(X, y)
        >>> mse = np.mean((y - X @ beta) ** 2)
    """
    # OLS is equivalent to Ridge with alpha=0
    return ridge_regression(X, y, alpha=0.0)


def predict(X: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """
    Make predictions using fitted coefficients.
    
    Args:
        X: Feature matrix of shape (n_samples, n_features)
        beta: Coefficient vector of shape (n_features,)
    
    Returns:
        Predictions of shape (n_samples,)
    """
    return X @ beta
