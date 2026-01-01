"""
Lasso Regression: Feature Selection via L1 Regularization

This script demonstrates the complete Lasso regression implementation,
comparing it with Ridge and OLS regression on synthetic data.

The experiment reproduces the results from the document:
"Lasso Regression (L1 Regularization): Feature Selection via Shrinkage"
"""

import numpy as np
from data_utils import generate_synthetic_data
from experiments import run_comparison_experiment
from visualizations import create_all_visualizations


def main():
    """
    Main demonstration script.
    
    Generates synthetic data, runs comparison experiments across multiple
    alpha values, prints results, and creates visualizations.
    """
    print("\n" + "=" * 80)
    print("LASSO REGRESSION DEMONSTRATION")
    print("=" * 80)
    print("\nThis demonstration reproduces the results from the document:")
    print("'Lasso Regression (L1 Regularization): Feature Selection via Shrinkage'")
    print("=" * 80)
    
    # Generate synthetic data matching the document
    print("\n1. Generating Synthetic Data")
    print("-" * 80)
    n_samples = 100
    n_features = 10
    noise_std = 0.5
    random_seed = 42
    
    X, y, true_beta = generate_synthetic_data(
        n_samples=n_samples,
        n_features=n_features,
        noise_std=noise_std,
        random_seed=random_seed
    )
    
    print(f"Generated {n_samples} samples with {n_features} features")
    print(f"Noise standard deviation: {noise_std}")
    print(f"Random seed: {random_seed}")
    print(f"True number of non-zero coefficients: {np.sum(true_beta != 0)}")
    print()
    
    # Run comparison experiments
    print("2. Running Comparison Experiments")
    print("-" * 80)
    alphas = [0.01, 0.1, 0.5, 1.0]
    print(f"Testing alpha values: {alphas}\n")
    
    results = run_comparison_experiment(
        X, y, 
        alphas=alphas,
        true_beta=true_beta,
        verbose=True
    )
    
    # Create visualizations
    print("\n3. Creating Visualizations")
    print("-" * 80)
    create_all_visualizations(
        X, y,
        results=results,
        true_beta=true_beta,
        output_dir='outputs',
        show=False  # Set to True to display plots interactively
    )
    
    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print("\nKey Observations:")
    print("- Lasso achieves sparsity (sets coefficients to zero) as alpha increases")
    print("- Ridge shrinks coefficients but maintains all features")
    print("- OLS has lowest training error but no regularization")
    print("- Higher alpha in Lasso leads to more feature selection but higher MSE")
    print("\nFor this sparse dataset (6 non-zero true coefficients):")
    print("- Lasso with alpha=0.1 recovers most of the true sparsity pattern")
    print("- Ridge maintains all features regardless of alpha")
    print("- Lasso is preferred when interpretability and feature selection matter")
    print("\nAll results and visualizations saved to the 'outputs/' directory")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
