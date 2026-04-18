import numpy as np
from sklearn.svm import SVC

class LinearSVM2D:
    def __init__(self, C=1.0):
        self.model = SVC(kernel="linear", C=C)
        self._is_fit = False

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        if X.ndim != 2 or X.shape[1] != 2:
            raise ValueError("X must have shape (N, 2).")
        if y.ndim != 1 or y.shape[0] != X.shape[0]:
            raise ValueError("y must have shape (N,) and match X.")
        if len(np.unique(y)) != 2:
            raise ValueError("y must contain exactly two classes.")

        self.model.fit(X, y)
        self._is_fit = True

    def get_line_coefficients(self):
        if not self._is_fit:
            raise ValueError("Model must be fit before retrieving coefficients.")

        w = self.model.coef_[0]       # [w1, w2]
        b = self.model.intercept_[0]  # scalar
        return w, b

    def predict(self, X):
        if not self._is_fit:
            raise ValueError("Model must be fit before prediction.")
        X = np.asarray(X, dtype=float)
        return self.model.predict(X)

    def decision_function(self, X):
        if not self._is_fit:
            raise ValueError("Model must be fit before evaluation.")
        X = np.asarray(X, dtype=float)
        return self.model.decision_function(X)

    def get_slope_intercept(self):
        """
        Returns slope m and intercept c for y = mx + c.
        Only valid if w[1] != 0.
        """
        w, b = self.get_line_coefficients()

        if np.isclose(w[1], 0):
            raise ValueError("Decision boundary is vertical; slope-intercept form is undefined.")

        m = -w[0] / w[1]
        c = -b / w[1]
        return m, c