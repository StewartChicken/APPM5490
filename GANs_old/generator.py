
import numpy as np

class Generator:
    def __init__(
        self,
        mu: np.ndarray | None = None,
        L: np.ndarray | None = None,
        latent_dim: int = 2,
        rng: np.random.Generator | None = None,
    ) -> None:
        if latent_dim != 2:
            raise ValueError("This Generator is intended for R^2, so latent_dim must be 2.")

        self.latent_dim = latent_dim
        self.data_dim = 2
        self.rng = rng if rng is not None else np.random.default_rng()

        self.mu = np.zeros(2, dtype=float) if mu is None else np.asarray(mu, dtype=float)
        self.L = np.eye(2, dtype=float) if L is None else np.asarray(L, dtype=float)

        if self.mu.shape != (2,):
            raise ValueError("mu must have shape (2,).")
        if self.L.shape != (2, 2):
            raise ValueError("L must have shape (2, 2).")
        
    # ------------------------------------------------------------------
    # Prior on input noise variables p_z(z)
    # ------------------------------------------------------------------
    def sample_noise(self) -> np.ndarray:
        """
        Sample a single latent noise vector z ~ N(0, I_2).

        Returns
        -------
        np.ndarray of shape (2,)
            A single latent sample.
        """
        return self.rng.standard_normal(self.latent_dim)
    
    def sample_noise_batch(self, n: int) -> np.ndarray:
        """
        Sample a batch of latent noise vectors z ~ N(0, I_2).

        Parameters
        ----------
        n : int
            Number of latent samples.

        Returns
        -------
        np.ndarray of shape (n, 2)
            Batch of latent samples.
        """
        if n <= 0:
            raise ValueError("n must be positive.")
        return self.rng.standard_normal((n, self.latent_dim))
    
    # ------------------------------------------------------------------
    # Mapping to data space x = G(z; theta_g)
    # ------------------------------------------------------------------
    def forward(self, z: np.ndarray) -> np.ndarray:
        """
        Map latent noise z to data space via x = mu + L z.

        Parameters
        ----------
        z : np.ndarray of shape (2,)
            Latent noise vector.

        Returns
        -------
        np.ndarray of shape (2,)
            Generated data point in R^2.
        """
        z = np.asarray(z, dtype=float)
        if z.shape != (2,):
            raise ValueError("z must have shape (2,).")
        return self.mu + self.L @ z
    
    def forward_batch(self, z_batch: np.ndarray) -> np.ndarray:
        """
        Map a batch of latent samples to data space.

        Parameters
        ----------
        z_batch : np.ndarray of shape (n, 2)
            Batch of latent noise vectors.

        Returns
        -------
        np.ndarray of shape (n, 2)
            Batch of generated points in R^2.
        """
        z_batch = np.asarray(z_batch, dtype=float)
        if z_batch.ndim != 2 or z_batch.shape[1] != 2:
            raise ValueError("z_batch must have shape (n, 2).")
        return self.mu + z_batch @ self.L.T
    
    # ------------------------------------------------------------------
    # Sampling from the generator's induced distribution p_g
    # ------------------------------------------------------------------
    def sample(self) -> np.ndarray:
        """
        Sample a single data point from the generator's distribution p_g.

        This is the main method you asked for:
            1. Sample z ~ p_z
            2. Return x = G(z)

        Returns
        -------
        np.ndarray of shape (2,)
            A single generated data point.
        """
        z = self.sample_noise()
        return self.forward(z)
    
    def sample_batch(self, n: int) -> np.ndarray:
        """
        Sample a batch of generated data points from p_g.

        Parameters
        ----------
        n : int
            Number of generated samples.

        Returns
        -------
        np.ndarray of shape (n, 2)
            Batch of generated data points.
        """
        z_batch = self.sample_noise_batch(n)
        return self.forward_batch(z_batch)
    
    # ------------------------------------------------------------------
    # Distribution utilities
    # ------------------------------------------------------------------
    @property
    def covariance(self) -> np.ndarray:
        """
        Return the covariance matrix Sigma = L L^T.

        Returns
        -------
        np.ndarray of shape (2, 2)
            Covariance matrix of the generator distribution.
        """
        return self.L @ self.L.T
    
    def set_parameters(self, mu: np.ndarray, L: np.ndarray) -> None:
        """
        Update generator parameters.

        Parameters
        ----------
        mu : np.ndarray of shape (2,)
            New mean vector.
        L : np.ndarray of shape (2, 2)
            New linear map.
        """
        mu = np.asarray(mu, dtype=float)
        L = np.asarray(L, dtype=float)

        if mu.shape != (2,):
            raise ValueError("mu must have shape (2,).")
        if L.shape != (2, 2):
            raise ValueError("L must have shape (2, 2).")

        self.mu = mu
        self.L = L

    def get_parameters(self) -> dict:
        """
        Return current generator parameters.

        Returns
        -------
        dict
            Dictionary containing mu, L, and covariance.
        """
        return {
            "mu": self.mu.copy(),
            "L": self.L.copy(),
            "covariance": self.covariance.copy(),
        }

    def log_prob(self, x: np.ndarray) -> float:
        """
        Compute log p_g(x) under the induced Gaussian N(mu, Sigma).

        Parameters
        ----------
        x : np.ndarray of shape (2,)
            Point in data space.

        Returns
        -------
        float
            Log-density at x.
        """
        x = np.asarray(x, dtype=float)
        if x.shape != (2,):
            raise ValueError("x must have shape (2,).")

        Sigma = self.covariance
        diff = x - self.mu

        sign, logdet = np.linalg.slogdet(Sigma)
        if sign <= 0:
            raise ValueError("Covariance matrix is not positive definite.")

        inv_sigma = np.linalg.inv(Sigma)
        quad = diff.T @ inv_sigma @ diff

        d = 2
        return -0.5 * (d * np.log(2.0 * np.pi) + logdet + quad)

if __name__ == "__main__":
    # Example usage / quick sanity check
    gen = Generator(
        mu=np.array([2.0, -1.0]),
        L=np.array([[1.5, 0.3],
                    [0.0, 0.7]])
    )

    print("Generator parameters:")
    params = gen.get_parameters()
    print("mu =", params["mu"])
    print("L =\n", params["L"])
    print("Sigma =\n", params["covariance"])

    x = gen.sample()
    print("\nSingle generated sample:")
    print(x)

    batch = gen.sample_batch(5)
    print("\nBatch of 5 generated samples:")
    print(batch)