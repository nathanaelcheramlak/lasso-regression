"""
Visualization Functions for Lasso Regression Analysis

This module provides comprehensive plotting functions for analyzing
Lasso regression results, including coefficient paths, MSE comparisons,
and prediction quality.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Optional
import os


def plot_coefficient_paths(
    X: np.ndarray,
    y: np.ndarray,
    alphas: np.ndarray = None,
    true_beta: np.ndarray = None,
    save_path: Optional[str] = None,
    show: bool = True
) -> None:
    """
    Plot how Lasso coefficients change with regularization strength.
    
    Creates a plot showing the coefficient path for each feature as alpha
    increases. This visualizes the shrinkage and sparsity-inducing effect
    of L1 regularization.
    
    Args:
        X: Feature matrix
        y: Target vector
        alphas: Array of alpha values. If None, uses logspace(-3, 0, 50)
        true_beta: True coefficients (if available) for reference lines
        save_path: Path to save the plot. If None, doesn't save
        show: Whether to display the plot
    
    Examples:
        >>> from data_utils import generate_synthetic_data
        >>> X, y, true_beta = generate_synthetic_data()
        >>> plot_coefficient_paths(X, y, true_beta=true_beta)
    """
    from experiments import extract_coefficient_paths
    
    if alphas is None:
        alphas = np.logspace(-3, 0, 50)
    
    # Extract coefficient paths
    coefs = extract_coefficient_paths(X, y, alphas, method='lasso')
    
    # Create plot
    plt.figure(figsize=(12, 6))
    
    n_features = X.shape[1]
    colors = plt.cm.tab10(np.linspace(0, 1, n_features))
    
    for i in range(n_features):
        plt.plot(alphas, coefs[:, i], label=f'Feature {i}', 
                color=colors[i], linewidth=2)
    
    plt.xscale('log')
    plt.xlabel('Regularization Parameter (α)', fontsize=12)
    plt.ylabel('Coefficient Value', fontsize=12)
    plt.title('Lasso Coefficient Paths', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)
    plt.axhline(y=0, color='k', linestyle='--', alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved coefficient paths plot to: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_mse_comparison(
    results: Dict,
    save_path: Optional[str] = None,
    show: bool = True
) -> None:
    """
    Plot MSE comparison between Lasso and Ridge across alpha values.
    
    Args:
        results: Results dictionary from run_comparison_experiment
        save_path: Path to save the plot
        show: Whether to display the plot
    
    Examples:
        >>> from data_utils import generate_synthetic_data
        >>> from experiments import run_comparison_experiment
        >>> X, y, true_beta = generate_synthetic_data()
        >>> results = run_comparison_experiment(X, y, [0.01, 0.1, 0.5, 1.0], true_beta, verbose=False)
        >>> plot_mse_comparison(results)
    """
    alphas = sorted(results['lasso'].keys())
    
    mse_lasso = [results['lasso'][alpha]['mse'] for alpha in alphas]
    mse_ridge = [results['ridge'][alpha]['mse'] for alpha in alphas]
    mse_ols = results['ols']['mse']
    
    plt.figure(figsize=(10, 6))
    
    plt.plot(alphas, mse_lasso, 'o-', label='Lasso', 
            linewidth=2, markersize=8, color='#e74c3c')
    plt.plot(alphas, mse_ridge, 's-', label='Ridge', 
            linewidth=2, markersize=8, color='#3498db')
    plt.axhline(y=mse_ols, color='#2ecc71', linestyle='--', 
               linewidth=2, label='OLS')
    
    plt.xscale('log')
    plt.xlabel('Regularization Parameter (α)', fontsize=12)
    plt.ylabel('Mean Squared Error', fontsize=12)
    plt.title('MSE Comparison: Lasso vs Ridge vs OLS', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved MSE comparison plot to: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_sparsity_vs_alpha(
    results: Dict,
    save_path: Optional[str] = None,
    show: bool = True
) -> None:
    """
    Plot sparsity (number of zero coefficients) vs alpha for Lasso and Ridge.
    
    Args:
        results: Results dictionary from run_comparison_experiment
        save_path: Path to save the plot
        show: Whether to display the plot
    """
    alphas = sorted(results['lasso'].keys())
    
    sparsity_lasso = [results['lasso'][alpha]['sparsity'] for alpha in alphas]
    sparsity_ridge = [results['ridge'][alpha]['sparsity'] for alpha in alphas]
    
    plt.figure(figsize=(10, 6))
    
    plt.plot(alphas, sparsity_lasso, 'o-', label='Lasso', 
            linewidth=2, markersize=8, color='#e74c3c')
    plt.plot(alphas, sparsity_ridge, 's-', label='Ridge', 
            linewidth=2, markersize=8, color='#3498db')
    
    plt.xscale('log')
    plt.xlabel('Regularization Parameter (α)', fontsize=12)
    plt.ylabel('Number of Zero Coefficients', fontsize=12)
    plt.title('Feature Selection: Sparsity vs Regularization', 
             fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved sparsity plot to: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_predictions(
    X: np.ndarray,
    y: np.ndarray,
    beta: np.ndarray,
    method_name: str = 'Lasso',
    save_path: Optional[str] = None,
    show: bool = True
) -> None:
    """
    Plot predicted vs actual values.
    
    Args:
        X: Feature matrix
        y: True target values
        beta: Fitted coefficients
        method_name: Name of the method for the title
        save_path: Path to save the plot
        show: Whether to display the plot
    """
    from lasso_regression import predict
    from experiments import calculate_mse
    
    y_pred = predict(X, beta)
    mse = calculate_mse(y, y_pred)
    
    plt.figure(figsize=(8, 8))
    
    plt.scatter(y, y_pred, alpha=0.6, s=50, color='#3498db', edgecolors='k', linewidth=0.5)
    
    # Perfect prediction line
    min_val = min(y.min(), y_pred.min())
    max_val = max(y.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], 
            'r--', linewidth=2, label='Perfect Prediction')
    
    plt.xlabel('Actual Values', fontsize=12)
    plt.ylabel('Predicted Values', fontsize=12)
    plt.title(f'{method_name} Predictions (MSE = {mse:.4f})', 
             fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.axis('equal')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved predictions plot to: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def create_all_visualizations(
    X: np.ndarray,
    y: np.ndarray,
    results: Dict,
    true_beta: np.ndarray = None,
    output_dir: str = 'outputs',
    show: bool = False
) -> None:
    """
    Create and save all visualization plots.
    
    Args:
        X: Feature matrix
        y: Target vector
        results: Results from run_comparison_experiment
        true_beta: True coefficients (optional)
        output_dir: Directory to save plots
        show: Whether to display plots
    """
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    print("\nGenerating visualizations...")
    print("-" * 80)
    
    # Coefficient paths
    plot_coefficient_paths(
        X, y, 
        true_beta=true_beta,
        save_path=os.path.join(output_dir, 'coefficient_paths.png'),
        show=show
    )
    
    # MSE comparison
    plot_mse_comparison(
        results,
        save_path=os.path.join(output_dir, 'mse_comparison.png'),
        show=show
    )
    
    # Sparsity vs alpha
    plot_sparsity_vs_alpha(
        results,
        save_path=os.path.join(output_dir, 'sparsity_vs_alpha.png'),
        show=show
    )
    
    # Predictions for best Lasso model (alpha=0.1)
    best_alpha = 0.1
    if best_alpha in results['lasso']:
        beta_lasso = results['lasso'][best_alpha]['beta']
        plot_predictions(
            X, y, beta_lasso,
            method_name=f'Lasso (α={best_alpha})',
            save_path=os.path.join(output_dir, 'predictions.png'),
            show=show
        )
    
    print(f"\nAll visualizations saved to: {output_dir}/")
    print("-" * 80)
