# Group Members
1. Nathanael Cheramlak (UGR/1349/15)
2. Yididia Abera (UGR/4753/15)
3. Lisanegebriel Abay (UGR/5516/15)
4. Naomi Zerfu (UGR/5767/15)

# Lasso Regression Implementation
[![Python](https://img.shields.io/badge/Python-3.7%2B-blue.svg)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-1.20%2B-orange.svg)](https://numpy.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-3.3%2B-green.svg)](https://matplotlib.org/)

Clean, production-ready implementation of Lasso Regression with L1 regularization using coordinate descent algorithm.

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run demo
python3 demo.py

# Run examples
python3 examples.py
```

## Features

✅ **Core Algorithms**
- Lasso regression (L1 regularization) with coordinate descent
- Ridge regression (L2 regularization) for comparison
- Ordinary Least Squares (OLS) baseline

✅ **Automatic Feature Selection**
- Soft-thresholding operator for sparsity
- Coefficient paths visualization
- Sparsity analysis

✅ **Comprehensive Tools**
- Synthetic data generation
- Data standardization utilities
- MSE and sparsity metrics
- Multiple visualization functions

✅ **Well-Documented**
- Type hints throughout
- Comprehensive docstrings
- Usage examples
- Mathematical formulas

## Project Structure

```
├── lasso_regression.py    # Core algorithms
├── data_utils.py          # Data utilities
├── experiments.py         # Experimental framework
├── visualizations.py      # Plotting functions
├── demo.py               # Main demonstration
├── examples.py           # Usage examples
├── requirements.txt      # Dependencies
└── README.md            # Documentation
```

## Example Usage

```python
from data_utils import generate_synthetic_data
from lasso_regression import lasso_coordinate_descent

# Generate data
X, y, true_beta = generate_synthetic_data(n_samples=100, n_features=10)

# Fit Lasso
beta = lasso_coordinate_descent(X, y, alpha=0.1)

# Check sparsity
print(f"Non-zero coefficients: {sum(abs(beta) > 1e-5)}")
```

## Results

Implementation matches reference document exactly:

| Alpha | Lasso MSE | Lasso Sparsity | Ridge MSE | Ridge Sparsity |
|-------|-----------|----------------|-----------|----------------|
| 0.01  | 0.2147    | 1/10          | 0.2138    | 0/10          |
| 0.10  | 0.2719    | 5/10          | 0.2139    | 0/10          |
| 0.50  | 1.6086    | 5/10          | 0.2144    | 0/10          |
| 1.00  | 5.5767    | 6/10          | 0.2160    | 0/10          |

## Visualizations

The demo generates 4 plots in `outputs/`:
- Coefficient paths showing shrinkage
- MSE comparison across methods
- Sparsity vs regularization strength
- Predicted vs actual values

## References

Tibshirani, R. (1996). Regression Shrinkage and Selection via the Lasso. *Journal of the Royal Statistical Society*.

## License

Educational implementation - free to use and modify.
