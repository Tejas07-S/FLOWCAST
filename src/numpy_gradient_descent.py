"""Ordinary least squares trained directly with batch gradient descent.

Pulled out of train_baselines.py into its own module. joblib/pickle stores a
class by its import path, and a class defined inside a script that is run
directly gets pickled against `__main__` — which makes the file unloadable
from anywhere except that exact script. Keeping the class here instead means
`models/volume_numpy_gradient_descent.joblib` can be loaded from the
dashboard, tests, or any other script via
`from numpy_gradient_descent import NumpyGradientDescent`.
"""
import numpy as np


class NumpyGradientDescent:
    def __init__(self, learning_rate=.03, iterations=250):
        self.learning_rate = learning_rate
        self.iterations = iterations

    def fit(self, x, y):
        self.w = np.zeros(x.shape[1])
        self.b = 0.
        m = len(x)
        for _ in range(self.iterations):
            error = x @ self.w + self.b - y
            self.w -= self.learning_rate * (2 / m) * (x.T @ error)
            self.b -= self.learning_rate * 2 * error.mean()
        return self

    def predict(self, x):
        return x @ self.w + self.b
