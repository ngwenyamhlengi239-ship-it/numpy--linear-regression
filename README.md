# NumPy Linear Regression from Scratch

A complete linear regression implementation built primarily with NumPy, NumPy arrays, and object-oriented programming principles. The project supports CSV and SQL data loading, preprocessing, train/development splitting, polynomial features, regularized optimization, metrics, and model visualization.

This project does not use a high-level machine-learning library for training or prediction.

## Features

- CSV and SQLAlchemy-compatible SQL data loading
- Stratified train/development splitting for regression using target quantile bins
- NumPy Z-score standardization
- Polynomial feature expansion
- MSE loss with L2 regularization
- MAE loss with L1 regularization when target outliers are detected
- Mini-batch gradient descent
- Damped Newton's method
- Gradient clipping and parameter clipping
- Finite-value validation and early stopping
- MSE, RMSE, MAE, and R-squared metrics
- Learning curve and residual visualizations
- Object-oriented estimator classes

## Project Structure

- `DataLoader` — Loads data from CSV or SQL.
- `RegressionStratifiedSplitter` — Creates an approximately stratified regression split.
- `NumPyStandardScaler` — Performs Z-score normalization.
- `PolynomialFeaturesNumPy` — Generates polynomial terms and interactions.
- `BaseLinearRegressor` — Provides the common estimator interface.
- `NumPyLinearRegressor` — Implements the optimization algorithms.
- `MetricsMixin` — Calculates and prints regression metrics.
- `run_experiment` — Coordinates preprocessing, training, evaluation, and plotting.

## Requirements

```bash
pip install numpy pandas matplotlib scikit-learn sqlalchemy
```

Python 3.9 or later is recommended.

## Data Requirements

The dataset should already be clean:

- No missing values
- Numeric feature columns
- A numeric target column
- Categorical features already encoded
- Finite values without `NaN` or `infinity`

## Usage

### CSV file

```bash
python numpy_linear_regression.py --csv your_data.csv --target target_column
```

### Degree-two polynomial model

```bash
python numpy_linear_regression.py --csv your_data.csv --target target_column --degree 2
```

### Force mini-batch gradient descent

```bash
python numpy_linear_regression.py --csv your_data.csv --target target_column --method mini_batch
```

### Load data with SQL

```bash
python numpy_linear_regression.py \
  --sql-url "sqlite:///my_database.db" \
  --query "SELECT * FROM my_table" \
  --target target_column
```

Replace the SQL URL and query with your own database connection and query.

## Command-Line Options

| Option | Description | Default |
|---|---|---|
| `--csv` | Path to a CSV dataset | None |
| `--sql-url` | SQLAlchemy database URL | None |
| `--query` | SQL query used to retrieve data | None |
| `--target` | Target column name | Required |
| `--test-size` | Development set fraction | `0.20` |
| `--random-state` | Random seed | `42` |
| `--degree` | Polynomial feature degree | `1` |
| `--method` | `auto`, `newton`, or `mini_batch` | `auto` |
| `--learning-rate` | Mini-batch learning rate | `0.01` |
| `--epochs` | Maximum epochs or Newton iterations | `1000` |
| `--batch-size` | Mini-batch size | `32` |
| `--l2` | L2 regularization strength | `0.01` |
| `--patience` | Early-stopping patience | `30` |

## How the Model Works

### Standard Objective

The standard model minimizes:

\[
J(w,b)=\frac{1}{2m}\sum_{i=1}^{m}(y_i-\hat y_i)^2+
\frac{\lambda}{2}\sum_{j=1}^{n}w_j^2
\]

The model uses either mini-batch gradient descent or damped Newton optimization for this objective.

### Robust Objective

When at least 5% of training targets are identified as potential outliers using the median absolute deviation, the model switches to:

\[
J(w,b)=\frac{1}{m}\sum_{i=1}^{m}|y_i-\hat y_i|
+\lambda\sum_{j=1}^{n}|w_j|
\]

For this nonsmooth objective, the project uses mini-batch subgradient optimization.

## Automatic Method Selection

When `--method auto` is selected:

- Newton's method is used for datasets with up to 5,000 rows and 500 expanded features.
- Mini-batch gradient descent is used for larger feature matrices or datasets.
- Robust mode always uses mini-batch gradient descent.

## Generated Visualizations

Running the script creates:

- `numpy_learning_curve.png` — Monitored objective value by epoch or Newton iteration.
- `numpy_errors.png` — Training and development residual distributions.

## Example Output

The program prints:

- Dataset size and target statistics
- Train/development split sizes
- Expanded feature count
- Detected target outliers
- Selected optimization method
- Training and development MSE
- Training and development RMSE
- Training and development MAE
- Training and development R-squared
- Early-stopping information
- Final model parameters

## Notes

- Polynomial degree three or higher produces a complexity warning because the number of features grows quickly.
- Preprocessing is fitted only on training data.
- Development data is used for monitoring and early stopping, not as training data.
- SQL credentials should be kept private and should not be committed to GitHub.
- The project uses scikit-learn for the train/development split, while model training and prediction are implemented in NumPy.
