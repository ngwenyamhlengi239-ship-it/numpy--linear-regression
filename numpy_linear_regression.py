"""
NUMPY LINEAR REGRESSION FROM FIRST PRINCIPLES
=============================================

Features
--------
- CSV or SQL data loading (SQL query is supplied by the user)
- Stratified train/dev split for regression using target quantile bins
- NumPy Z-score standardization
- Polynomial feature expansion with a complexity warning above degree 3
- L2-regularized MSE, or robust MAE + L1 mode when outliers are detected
- Mini-batch gradient descent and damped Newton's method
- Gradient clipping, parameter clipping, finite-value checks and early stopping
- Train/dev metrics: MSE, RMSE, MAE and R-squared
- Matplotlib learning curves and model comparison plots

Dependencies:
    pip install numpy pandas matplotlib scikit-learn sqlalchemy

Example:
    python numpy_linear_regression.py --csv your_data.csv --target target_column
    python numpy_linear_regression.py --csv your_data.csv --target target_column --method mini_batch
    python numpy_linear_regression.py --csv your_data.csv --target target_column --degree 2
    python numpy_linear_regression.py --sql-url "sqlite:///my_database.db" --query "SELECT * FROM my_table" --target target_column

The SQL connection URL and query are examples. Supply your own credentials/query.
The script assumes the selected data is already clean and numeric.
"""

from __future__ import annotations

import argparse
import logging
import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split


# ----------------------------- logging --------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
LOGGER = logging.getLogger("NumPyLinearRegression")


# ----------------------------- configuration --------------------------------

@dataclass
class RegressionConfig:
    target: str
    test_size: float = 0.20
    random_state: int = 42
    shuffle: bool = True
    degree: int = 1
    method: str = "auto"              # auto, mini_batch, newton
    learning_rate: float = 0.01
    epochs: int = 1000
    batch_size: int = 32
    l2_lambda: float = 0.01
    patience: int = 30
    tolerance: float = 1e-7
    gradient_clip: float = 10.0
    parameter_clip: float = 1e6
    outlier_threshold: float = 3.5
    max_newton_features: int = 500


# ----------------------------- data loading ---------------------------------

class DataLoader:
    """Loads already-clean data from CSV or from a user-provided SQL query."""

    @staticmethod
    def from_csv(path: str, target: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
        file_path = Path(path)
        if not file_path.is_file():
            raise FileNotFoundError(f"CSV file was not found: {path}")
        frame = pd.read_csv(path)
        return DataLoader._extract(frame, target)

    @staticmethod
    def from_sql(connection_url: str, query: str, target: str):
        if not connection_url or not query:
            raise ValueError("Both a SQL connection URL and SQL query are required.")
        try:
            from sqlalchemy import create_engine
        except ImportError as exc:
            raise ImportError("SQL loading requires SQLAlchemy: pip install sqlalchemy") from exc
        engine = create_engine(connection_url)
        try:
            with engine.connect() as connection:  # context manager closes connection
                frame = pd.read_sql_query(query, connection)
        finally:
            engine.dispose()
        return DataLoader._extract(frame, target)

    @staticmethod
    def _extract(frame: pd.DataFrame, target: str):
        if frame.empty:
            raise ValueError("The supplied dataset is empty.")
        if target not in frame.columns:
            raise KeyError(f"Target column '{target}' does not exist.")
        if frame.isna().any().any():
            raise ValueError("Missing values detected. This project assumes clean data; clean it before training.")
        y = frame[target].to_numpy(dtype=np.float64).reshape(-1, 1)
        X_frame = frame.drop(columns=[target])
        if X_frame.shape[1] == 0:
            raise ValueError("At least one feature column is required.")
        try:
            X = X_frame.to_numpy(dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise TypeError("All feature columns must be numeric and already encoded.") from exc
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("Infinite or non-finite values were detected in the dataset.")
        if len(X) < 10:
            warnings.warn("Very small dataset: estimates and validation metrics may be unstable.")
        return X, y, list(X_frame.columns)


# ----------------------------- split ----------------------------------------

class RegressionStratifiedSplitter:
    """Approximate stratification for regression by binning y into quantiles."""

    def __init__(self, test_size=0.2, random_state=42, shuffle=True, max_bins=10):
        if not 0 < test_size < 1:
            raise ValueError("test_size must be between 0 and 1.")
        self.test_size = test_size
        self.random_state = random_state
        self.shuffle = shuffle
        self.max_bins = max_bins

    def split(self, X, y):
        y_flat = np.asarray(y).reshape(-1)
        n_bins = min(self.max_bins, max(2, len(y_flat) // 10))
        try:
            bins = pd.qcut(y_flat, q=n_bins, labels=False, duplicates="drop")
            counts = pd.Series(bins).value_counts()
            stratify = bins if len(counts) > 1 and counts.min() >= 2 else None
        except ValueError:
            stratify = None

        if stratify is None:
            warnings.warn(
                "Could not create reliable target quantile strata; using an ordinary shuffled split."
            )
        return train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state,
            shuffle=self.shuffle, stratify=stratify
        )


# ----------------------------- preprocessing --------------------------------

class NumPyStandardScaler:
    """Z-score scaler: z = (x - training_mean) / training_std."""

    def __init__(self, clip_value=8.0):
        self.mean_ = None
        self.scale_ = None
        self.clip_value = float(clip_value)

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        self.mean_ = np.mean(X, axis=0)
        scale = np.std(X, axis=0)
        self.scale_ = np.where(scale < 1e-12, 1.0, scale)
        return self

    def transform(self, X):
        if self.mean_ is None:
            raise RuntimeError("Scaler must be fitted before transform.")
        Z = (np.asarray(X, dtype=np.float64) - self.mean_) / self.scale_
        return np.clip(Z, -self.clip_value, self.clip_value)

    def fit_transform(self, X):
        return self.fit(X).transform(X)


class PolynomialFeaturesNumPy:
    """Creates powers and pairwise interactions without expanding the bias column."""

    def __init__(self, degree=1):
        if degree < 1:
            raise ValueError("Polynomial degree must be at least 1.")
        self.degree = int(degree)
        if self.degree > 3:
            warnings.warn(
                f"Polynomial degree {self.degree} can overfit and create many features. "
                "Use cross-validation and regularization."
            )
        self.n_input_features_ = None

    def fit_transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        self.n_input_features_ = X.shape[1]
        columns = [X]
        if self.degree >= 2:
            columns.extend(
                (X[:, i:i+1] * X[:, j:j+1])
                for i in range(X.shape[1]) for j in range(i, X.shape[1])
            )
        if self.degree >= 3:
            columns.extend(
                (X[:, i:i+1] * X[:, j:j+1] * X[:, k:k+1])
                for i in range(X.shape[1])
                for j in range(i, X.shape[1])
                for k in range(j, X.shape[1])
            )
        result = np.concatenate(columns, axis=1)
        return np.clip(result, -1e8, 1e8)


# ----------------------------- metrics mixin --------------------------------

class MetricsMixin:
    @staticmethod
    def calculate_metrics(y_true, y_pred):
        y_true = np.asarray(y_true, dtype=np.float64).reshape(-1, 1)
        y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1, 1)
        error = y_true - y_pred
        mse = float(np.mean(np.square(error)))
        mae = float(np.mean(np.abs(error)))
        rmse = float(np.sqrt(mse))
        denominator = float(np.sum(np.square(y_true - np.mean(y_true))))
        r2 = float(1.0 - np.sum(np.square(error)) / denominator) if denominator > 1e-12 else float("nan")
        return {"MSE": mse, "RMSE": rmse, "MAE": mae, "R2": r2}

    @staticmethod
    def print_metrics(label, metrics):
        print(f"\n{label} performance")
        print("-" * 42)
        for name, value in metrics.items():
            print(f"{name:>8}: {value:,.6f}")


# ----------------------------- model base -----------------------------------

class BaseLinearRegressor(ABC):
    """Abstract estimator: demonstrates inheritance and a shared fit/predict API."""

    def __init__(self, l2_lambda=0.01, parameter_clip=1e6):
        self.l2_lambda = float(l2_lambda)
        self.parameter_clip = float(parameter_clip)
        self.weights_ = None
        self.bias_ = 0.0
        self.loss_history_ = []
        self.best_epoch_ = 0

    def __repr__(self):
        return f"{self.__class__.__name__}(l2_lambda={self.l2_lambda})"

    def __str__(self):
        return repr(self)

    def __call__(self, X):
        return self.predict(X)

    def predict(self, X):
        if self.weights_ is None:
            raise RuntimeError("Call fit before predict.")
        X = np.asarray(X, dtype=np.float64)
        predictions = X @ self.weights_ + self.bias_
        return np.clip(predictions, -self.parameter_clip, self.parameter_clip)

    @abstractmethod
    def fit(self, X, y, X_dev=None, y_dev=None):
        raise NotImplementedError


# Multiple inheritance: the estimator inherits the estimator contract and metric tools.
class NumPyLinearRegressor(BaseLinearRegressor, MetricsMixin):
    """
    First-principles linear regression.

    Standard objective:
        J = sum((y - (Xw+b))^2)/(2m) + lambda/2 * sum(w^2)

    Robust objective (when outliers are detected):
        J = mean(abs(y - prediction)) + lambda * sum(abs(w))
    """

    def __init__(
        self, method="newton", learning_rate=0.01, epochs=1000,
        batch_size=32, l2_lambda=0.01, patience=30, tolerance=1e-7,
        gradient_clip=10.0, parameter_clip=1e6, robust=False,
        max_newton_features=500, random_state=42
    ):
        super().__init__(l2_lambda=l2_lambda, parameter_clip=parameter_clip)
        self.method = method
        self.learning_rate = float(learning_rate)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.patience = int(patience)
        self.tolerance = float(tolerance)
        self.gradient_clip = float(gradient_clip)
        self.robust = bool(robust)
        self.max_newton_features = int(max_newton_features)
        self.random_state = int(random_state)
        self.n_features_in_ = None
        self.stop_reason_ = "Maximum iterations reached."

    def _objective(self, X, y):
        residual = y - self.predict(X)
        m = len(y)
        if self.robust:
            return float(np.mean(np.abs(residual)) + self.l2_lambda * np.sum(np.abs(self.weights_)))
        return float(
            np.sum(np.square(residual)) / (2.0 * m)
            + (self.l2_lambda / 2.0) * np.sum(np.square(self.weights_))
        )

    def _gradients(self, X, y):
        m = len(y)
        residual = self.predict(X) - y
        if self.robust:
            grad_w = (X.T @ np.sign(residual)) / m + self.l2_lambda * np.sign(self.weights_)
            grad_b = float(np.mean(np.sign(residual)))
        else:
            grad_w = (X.T @ residual) / m + self.l2_lambda * self.weights_
            grad_b = float(np.mean(residual))
        norm = np.linalg.norm(grad_w)
        if norm > self.gradient_clip:
            grad_w *= self.gradient_clip / (norm + 1e-12)
        grad_b = float(np.clip(grad_b, -self.gradient_clip, self.gradient_clip))
        return grad_w, grad_b

    def _check_parameters(self):
        if not np.isfinite(self.weights_).all() or not np.isfinite(self.bias_):
            raise FloatingPointError(
                "Non-finite model parameters detected. Reduce learning rate or feature scale."
            )
        self.weights_ = np.clip(self.weights_, -self.parameter_clip, self.parameter_clip)
        self.bias_ = float(np.clip(self.bias_, -self.parameter_clip, self.parameter_clip))

    def _fit_minibatch(self, X, y, X_dev, y_dev):
        rng = np.random.default_rng(self.random_state)
        best_loss = np.inf
        best_parameters = None
        stale_epochs = 0
        m = len(X)

        for epoch in range(self.epochs):
            indices = rng.permutation(m)
            for start in range(0, m, self.batch_size):
                batch_idx = indices[start:start + self.batch_size]
                X_batch, y_batch = X[batch_idx], y[batch_idx]
                grad_w, grad_b = self._gradients(X_batch, y_batch)

                self.weights_ -= self.learning_rate * grad_w
                self.bias_ -= self.learning_rate * grad_b
                self._check_parameters()

            # Early stopping monitors development loss; it does not train on dev data.
            monitor_X, monitor_y = (X_dev, y_dev) if X_dev is not None else (X, y)
            current_loss = self._objective(monitor_X, monitor_y)
            self.loss_history_.append(current_loss)

            if current_loss < best_loss - self.tolerance:
                best_loss = current_loss
                best_parameters = (self.weights_.copy(), self.bias_)
                self.best_epoch_ = epoch + 1
                stale_epochs = 0
            else:
                stale_epochs += 1

            if epoch == 0 or (epoch + 1) % 100 == 0:
                print(f"Epoch {epoch + 1:4d}/{self.epochs} | monitored loss: {current_loss:.8f}")

            if stale_epochs >= self.patience:
                self.stop_reason_ = (
                    f"Early stopping: monitored loss did not improve for {self.patience} epochs."
                )
                break

        if best_parameters is not None:
            self.weights_, self.bias_ = best_parameters

    def _fit_newton(self, X, y, X_dev, y_dev):
        if self.robust:
            raise ValueError("Newton's method is not suitable for the nonsmooth MAE + L1 objective.")
        if X.shape[1] > self.max_newton_features:
            raise MemoryError(
                f"Newton method limited to {self.max_newton_features} features; "
                "choose mini_batch for a large feature matrix."
            )

        # Include bias as the final parameter, but do not regularize it.
        design = np.column_stack([X, np.ones(len(X))])
        identity = np.eye(design.shape[1])
        regularizer = np.eye(design.shape[1])
        regularizer[-1, -1] = 0.0
        best_loss = np.inf
        best_theta = None
        stale = 0
        monitor_X, monitor_y = (X_dev, y_dev) if X_dev is not None else (X, y)

        for iteration in range(self.epochs):
            prediction = design @ np.r_[self.weights_.ravel(), self.bias_]
            residual = prediction.reshape(-1, 1) - y
            theta_current = np.r_[self.weights_.ravel(), self.bias_]
            gradient = ((design.T @ residual) / len(y)).ravel()
            gradient += self.l2_lambda * (regularizer @ theta_current)
            hessian = (design.T @ design) / len(y) + self.l2_lambda * regularizer

            try:
                # Damping stabilizes near-singular Hessians; solve is more stable than explicit inverse.
                damping = 1e-8
                step = np.linalg.solve(hessian + damping * identity, gradient)
            except np.linalg.LinAlgError:
                warnings.warn("Hessian solve failed; switching to mini-batch gradient descent.")
                self.method = "mini_batch"
                self._fit_minibatch(X, y, X_dev, y_dev)
                return

            theta = np.r_[self.weights_.ravel(), self.bias_] - step
            theta = np.clip(theta, -self.parameter_clip, self.parameter_clip)
            self.weights_ = theta[:-1].reshape(-1, 1)
            self.bias_ = float(theta[-1])
            self._check_parameters()

            current_loss = self._objective(monitor_X, monitor_y)
            self.loss_history_.append(current_loss)
            if current_loss < best_loss - self.tolerance:
                best_loss = current_loss
                best_theta = theta.copy()
                self.best_epoch_ = iteration + 1
                stale = 0
            else:
                stale += 1
            if iteration == 0 or (iteration + 1) % 25 == 0:
                print(f"Newton iteration {iteration + 1:4d}/{self.epochs} | monitored loss: {current_loss:.8f}")
            if stale >= self.patience:
                self.stop_reason_ = f"Newton early stopping after {self.patience} non-improving iterations."
                break

        if best_theta is not None:
            self.weights_ = best_theta[:-1].reshape(-1, 1)
            self.bias_ = float(best_theta[-1])

    def fit(self, X, y, X_dev=None, y_dev=None):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).reshape(-1, 1)
        if X.ndim != 2 or len(X) != len(y):
            raise ValueError("X must be 2D and have the same number of rows as y.")
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("Training data contains non-finite values.")
        if self.learning_rate <= 0 or self.epochs <= 0 or self.batch_size <= 0:
            raise ValueError("Learning rate, epochs and batch size must be positive.")

        self.n_features_in_ = X.shape[1]
        self.weights_ = np.zeros((self.n_features_in_, 1), dtype=np.float64)
        self.bias_ = 0.0
        self.loss_history_ = []

        print("\n" + "=" * 65)
        print(f"TRAINING NUMPY MODEL | method={self.method.upper()} | robust={self.robust}")
        print(f"Training rows: {len(X):,} | Features: {X.shape[1]:,}")
        print(f"Learning rate: {self.learning_rate} | Epochs/iterations: {self.epochs}")
        print(f"Regularization lambda: {self.l2_lambda}")
        print("=" * 65)

        if self.method == "newton":
            self._fit_newton(X, y, X_dev, y_dev)
        elif self.method == "mini_batch":
            self._fit_minibatch(X, y, X_dev, y_dev)
        else:
            raise ValueError("method must be 'newton' or 'mini_batch'.")

        self._check_parameters()
        print(f"\nTraining finished. {self.stop_reason_}")
        print(f"Best iteration/epoch: {self.best_epoch_}")
        print(f"Final bias: {self.bias_:.8f}")
        print(f"Weight vector shape: {self.weights_.shape}")
        return self


# ----------------------------- diagnostics ----------------------------------

def detect_outliers_by_mad(y, threshold=3.5):
    """Robust univariate target-outlier detector using median absolute deviation."""
    values = np.asarray(y).reshape(-1)
    median = np.median(values)
    mad = np.median(np.abs(values - median))
    if mad < 1e-12:
        return np.zeros(len(values), dtype=bool)
    modified_z = 0.6745 * (values - median) / mad
    return np.abs(modified_z) > threshold


def plot_learning_curve(model, filename="numpy_learning_curve.png"):
    if not model.loss_history_:
        warnings.warn("No loss history available to plot.")
        return
    plt.figure(figsize=(9, 5))
    plt.plot(np.arange(1, len(model.loss_history_) + 1), model.loss_history_, label="Monitored loss")
    plt.xlabel("Epoch / Newton iteration")
    plt.ylabel("Objective")
    plt.title("NumPy Linear Regression — Training Progress")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    print(f"Saved learning curve: {filename}")
    plt.show()


def plot_prediction_errors(y_train, train_pred, y_dev, dev_pred, filename="numpy_errors.png"):
    train_error = np.asarray(y_train).ravel() - np.asarray(train_pred).ravel()
    dev_error = np.asarray(y_dev).ravel() - np.asarray(dev_pred).ravel()
    plt.figure(figsize=(10, 5))
    plt.hist(train_error, bins=30, alpha=0.6, label="Training residuals")
    plt.hist(dev_error, bins=30, alpha=0.6, label="Development residuals")
    plt.axvline(0, linestyle="--", linewidth=1)
    plt.xlabel("Actual - predicted")
    plt.ylabel("Frequency")
    plt.title("NumPy Model — Training vs Development Errors")
    plt.legend()
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    print(f"Saved residual plot: {filename}")
    plt.show()


# ----------------------------- workflow -------------------------------------

def run_experiment(X, y, feature_names, config: RegressionConfig):
    print("\nDATASET OVERVIEW")
    print("-" * 42)
    print(f"Rows: {len(X):,} | Original features: {X.shape[1]}")
    print(f"Feature names: {feature_names}")
    print(f"Target mean: {np.mean(y):.6f} | Target std: {np.std(y):.6f}")

    X_train_raw, X_dev_raw, y_train, y_dev = RegressionStratifiedSplitter(
        test_size=config.test_size,
        random_state=config.random_state,
        shuffle=config.shuffle,
    ).split(X, y)

    print(f"\nSplit complete: train={len(X_train_raw):,} ({1-config.test_size:.0%}), "
          f"dev={len(X_dev_raw):,} ({config.test_size:.0%})")

    # Fit all preprocessing steps on training data only to prevent leakage.
    scaler = NumPyStandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_dev_scaled = scaler.transform(X_dev_raw)

    polynomial = PolynomialFeaturesNumPy(config.degree)
    X_train = polynomial.fit_transform(X_train_scaled)
    # The same deterministic expansion is applied to dev data.
    X_dev = polynomial.fit_transform(X_dev_scaled)

    print(f"Feature matrix after polynomial expansion: {X_train.shape}")
    outlier_mask = detect_outliers_by_mad(y_train, config.outlier_threshold)
    outlier_fraction = float(np.mean(outlier_mask))
    robust = outlier_fraction >= 0.05
    print(f"Potential target outliers (MAD rule): {outlier_mask.sum()} ({outlier_fraction:.1%})")
    if robust:
        warnings.warn(
            "At least 5% of training targets were flagged as potential outliers. "
            "Switching to MAE + L1 regularization (robust subgradient optimization)."
        )
        method = "mini_batch"
    else:
        method = config.method
        if method == "auto":
            # Newton is practical for smaller datasets and feature counts.
            method = "newton" if len(X_train) <= 5000 and X_train.shape[1] <= config.max_newton_features else "mini_batch"

    print(f"Selected optimization method: {method}")
    print(f"Selected objective: {'MAE + L1' if robust else 'MSE + L2'}")

    model = NumPyLinearRegressor(
        method=method,
        learning_rate=config.learning_rate,
        epochs=config.epochs,
        batch_size=config.batch_size,
        l2_lambda=config.l2_lambda,
        patience=config.patience,
        tolerance=config.tolerance,
        gradient_clip=config.gradient_clip,
        parameter_clip=config.parameter_clip,
        robust=robust,
        max_newton_features=config.max_newton_features,
        random_state=config.random_state,
    )
    model.fit(X_train, y_train, X_dev, y_dev)

    train_pred = model.predict(X_train)
    dev_pred = model.predict(X_dev)
    train_metrics = model.calculate_metrics(y_train, train_pred)
    dev_metrics = model.calculate_metrics(y_dev, dev_pred)

    print("\nMODEL SUMMARY")
    print("-" * 42)
    print(f"Model: {model}")
    print(f"Optimization: {method}")
    print(f"Objective: {'MAE + L1' if robust else 'MSE + L2'}")
    model.print_metrics("TRAINING SET", train_metrics)
    model.print_metrics("DEVELOPMENT SET", dev_metrics)

    plot_learning_curve(model)
    plot_prediction_errors(y_train, train_pred, y_dev, dev_pred)

    return {
        "model": model, "scaler": scaler, "polynomial": polynomial,
        "X_train": X_train, "X_dev": X_dev, "y_train": y_train, "y_dev": y_dev,
        "train_pred": train_pred, "dev_pred": dev_pred,
        "train_metrics": train_metrics, "dev_metrics": dev_metrics,
        "robust": robust, "method": method,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="First-principles NumPy linear regression.")
    parser.add_argument("--csv", type=str, help="Path to a clean CSV dataset.")
    parser.add_argument("--sql-url", type=str, help="SQLAlchemy connection URL.")
    parser.add_argument("--query", type=str, help="SQL SELECT query supplied by you.")
    parser.add_argument("--target", type=str, required=True, help="Name of the target column.")
    parser.add_argument("--test-size", type=float, default=0.20, help="Development fraction; default 0.20.")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--degree", type=int, default=1)
    parser.add_argument("--method", choices=["auto", "newton", "mini_batch"], default="auto")
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--l2", type=float, default=0.01, dest="l2_lambda")
    parser.add_argument("--patience", type=int, default=30)
    return parser.parse_args()


def main():
    args = parse_args()
    config = RegressionConfig(
        target=args.target, test_size=args.test_size,
        random_state=args.random_state, degree=args.degree,
        method=args.method, learning_rate=args.learning_rate,
        epochs=args.epochs, batch_size=args.batch_size,
        l2_lambda=args.l2_lambda, patience=args.patience,
    )
    if args.csv:
        X, y, names = DataLoader.from_csv(args.csv, config.target)
    elif args.sql_url and args.query:
        X, y, names = DataLoader.from_sql(args.sql_url, args.query, config.target)
    else:
        raise ValueError("Provide either --csv PATH or both --sql-url URL and --query SQL.")
    run_experiment(X, y, names, config)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, TypeError, KeyError, FileNotFoundError, ImportError,
            FloatingPointError, MemoryError) as error:
        LOGGER.exception("Experiment failed: %s", error)
        raise
