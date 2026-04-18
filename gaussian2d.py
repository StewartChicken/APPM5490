import numpy as np

class Gaussian2D:
    def __init__(self, mean, cov):
        self.set_mean(mean)
        self.set_covariance(cov)

    def sample(self, n=1):
        return np.random.multivariate_normal(self._mean, self._cov, size=n)

    def get_mean(self):
        return self._mean.copy()

    def set_mean(self, mean):
        mean = np.asarray(mean, dtype=float)
        if mean.shape != (2,):
            raise ValueError("Mean must be a 2D vector.")
        self._mean = mean

    def get_covariance(self):
        return self._cov.copy()

    def set_covariance(self, cov):
        cov = np.asarray(cov, dtype=float)
        if cov.shape != (2, 2):
            raise ValueError("Covariance must be a 2x2 matrix.")
        if not np.allclose(cov, cov.T):
            raise ValueError("Covariance matrix must be symmetric.")
        eigvals = np.linalg.eigvals(cov)
        if not np.all(eigvals > 0):
            raise ValueError("Covariance matrix must be positive definite.")
        self._cov = cov