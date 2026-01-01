import numpy as np
from lasso_regression import lasso_coordinate_descent, ridge_regression
from data_utils import generate_synthetic_data, standardize_data
from experiments import calculate_mse, calculate_sparsity


def example_1_basic_usage():
    """Example 1: Basic Lasso regression on synthetic data."""
    print("\n" + "="*60)
    print("Example 1: Basic Lasso Regression")
    print("="*60)
    
    # Generate data
    X, y, true_beta = generate_synthetic_data(n_samples=100, n_features=10)
    
    # Fit Lasso with alpha=0.1
    beta_lasso = lasso_coordinate_descent(X, y, alpha=0.1)
    
    # Calculate metrics
    y_pred = X @ beta_lasso
    mse = calculate_mse(y, y_pred)
    sparsity = calculate_sparsity(beta_lasso)
    
    print(f"True coefficients: {true_beta}")
    print(f"Lasso coefficients: {beta_lasso}")
    print(f"MSE: {mse:.4f}")
    print(f"Number of zero coefficients: {sparsity}/{len(beta_lasso)}")


def example_2_alpha_comparison():
    """Example 2: Compare different alpha values."""
    print("\n" + "="*60)
    print("Example 2: Comparing Different Alpha Values")
    print("="*60)
    
    X, y, _ = generate_synthetic_data()
    alphas = [0.01, 0.1, 0.5, 1.0]
    
    print(f"\n{'Alpha':<10} {'MSE':<10} {'Sparsity':<10}")
    print("-" * 30)
    
    for alpha in alphas:
        beta = lasso_coordinate_descent(X, y, alpha=alpha)
        mse = calculate_mse(y, X @ beta)
        sparsity = calculate_sparsity(beta)
        print(f"{alpha:<10.2f} {mse:<10.4f} {sparsity:<10}")


def example_3_lasso_vs_ridge():
    """Example 3: Compare Lasso and Ridge regression."""
    print("\n" + "="*60)
    print("Example 3: Lasso vs Ridge Regression")
    print("="*60)
    
    X, y, _ = generate_synthetic_data()
    alpha = 0.1
    
    # Fit both models
    beta_lasso = lasso_coordinate_descent(X, y, alpha=alpha)
    beta_ridge = ridge_regression(X, y, alpha=alpha)
    
    # Calculate metrics
    mse_lasso = calculate_mse(y, X @ beta_lasso)
    mse_ridge = calculate_mse(y, X @ beta_ridge)
    sparsity_lasso = calculate_sparsity(beta_lasso)
    sparsity_ridge = calculate_sparsity(beta_ridge)
    
    print(f"\nAlpha = {alpha}")
    print(f"\nLasso:")
    print(f"  MSE: {mse_lasso:.4f}")
    print(f"  Sparsity: {sparsity_lasso}/{len(beta_lasso)} coefficients set to zero")
    print(f"\nRidge:")
    print(f"  MSE: {mse_ridge:.4f}")
    print(f"  Sparsity: {sparsity_ridge}/{len(beta_ridge)} coefficients set to zero")
    print(f"\nConclusion: Lasso achieves feature selection, Ridge does not")


def example_4_standardization():
    """Example 4: Importance of data standardization."""
    print("\n" + "="*60)
    print("Example 4: Effect of Data Standardization")
    print("="*60)
    
    # Generate data with different scales
    np.random.seed(42)
    n, p = 100, 5
    X = np.random.randn(n, p)
    X[:, 0] *= 100  # First feature has much larger scale
    true_beta = np.array([1, 1, 1, 0, 0])
    y = X @ true_beta + 0.1 * np.random.randn(n)
    
    # Without standardization
    beta_unstd = lasso_coordinate_descent(X, y, alpha=0.1)
    
    # With standardization
    X_std, y_std, _ = standardize_data(X, y)
    beta_std = lasso_coordinate_descent(X_std, y_std, alpha=0.1)
    
    print("\nWithout standardization:")
    print(f"  Coefficients: {beta_unstd}")
    print(f"  Sparsity: {calculate_sparsity(beta_unstd)}")
    
    print("\nWith standardization:")
    print(f"  Coefficients: {beta_std}")
    print(f"  Sparsity: {calculate_sparsity(beta_std)}")
    
    print("\nConclusion: Standardization ensures fair treatment of all features")


if __name__ == "__main__":
    print("\n" + "="*60)
    print("LASSO REGRESSION - USAGE EXAMPLES")
    print("="*60)
    
    example_1_basic_usage()
    example_2_alpha_comparison()
    example_3_lasso_vs_ridge()
    example_4_standardization()
    
    print("\n" + "="*60)
    print("All examples completed!")
    print("="*60 + "\n")
