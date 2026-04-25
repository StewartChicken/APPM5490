import numpy as np
import matplotlib.pyplot as plt


class Visualizer:
    def __init__(self):
        plt.ion()  # interactive mode

        self.fig, self.ax = plt.subplots()
        self.ax.set_title("2D Gaussian + SVM")
        self.ax.set_xlabel("x")
        self.ax.set_ylabel("y")
        self.ax.grid(True)

        self.fig.show()
        self.fig.canvas.draw()

    def update(self, X, y, w, b, mean_pos=None, mean_neg=None):
        """
        X : (N, 2)
        y : (N,)
        w : (2,)
        b : scalar
        mean_pos : mean of +1 class (e.g., true distribution)
        mean_neg : mean of -1 class (e.g., generator)
        """

        X = np.asarray(X)
        y = np.asarray(y)
        w = np.asarray(w)

        self.ax.cla()

        # --- Separate classes ---
        pos = X[y == 1]
        neg = X[y == -1]

        # --- Plot samples (low opacity) ---
        if len(pos) > 0:
            self.ax.scatter(
                pos[:, 0], pos[:, 1],
                alpha=0.3,  # <-- low opacity
                s=30,
                label="Real samples"
            )

        if len(neg) > 0:
            self.ax.scatter(
                neg[:, 0], neg[:, 1],
                alpha=0.3,
                s=30,
                label="Generator samples"
            )

        # --- Plot means (bold) ---
        if mean_pos is not None:
            mean_pos = np.asarray(mean_pos)
            self.ax.scatter(
                mean_pos[0], mean_pos[1],
                s=180,
                marker='.',
                edgecolors=(0.2, 0.2, 0.2),
                linewidths=1,
                label="True mean",
                color=(0, 0.5, 1)
            )

        if mean_neg is not None:
            mean_neg = np.asarray(mean_neg)
            self.ax.scatter(
                mean_neg[0], mean_neg[1],
                s=180,
                marker='.',
                edgecolors=(0.2, 0.2, 0.2),
                linewidths=1,
                label="Generator mean",
                color=(1, 0.5, 0)
            )


        # --- Axis bounds ---
        x_min = -20
        x_max = 20
        y_min = -20
        y_max = 20

        # --- Ideal separator (halfway between means, perpendicular to mean vector) ---
        if mean_pos is not None and mean_neg is not None:
            mid = (mean_pos + mean_neg) / 2
            direction = mean_pos - mean_neg  # vector between means
            if not np.isclose(direction[1], 0):
                # perpendicular slope: -dx/dy
                x_vals = np.linspace(x_min, x_max, 200)
                y_vals = mid[1] - (direction[0] / direction[1]) * (x_vals - mid[0])
                self.ax.plot(x_vals, y_vals, linestyle="--", linewidth=1,
                             color=(0.5, 0.5, 0.5, 0.5), label="ideal separator")
            else:
                # perpendicular to a horizontal vector → vertical line
                self.ax.plot([mid[0], mid[0]], [y_min, y_max], linestyle="--",
                             linewidth=1, color=(0.5, 0.5, 0.5, 0.5), label="ideal separator")

        # --- Decision boundary ---
        if not np.isclose(w[1], 0):
            x_vals = np.linspace(x_min, x_max, 200)
            y_vals = -(w[0] * x_vals + b) / w[1]
            self.ax.plot(x_vals, y_vals, linewidth=1, label="decision boundary", color=(0, 1, 0, 0.6))

            # --- Margins (optional but nice) ---
            y_pos_margin = -(w[0] * x_vals + b - 1) / w[1]
            y_neg_margin = -(w[0] * x_vals + b + 1) / w[1]

            self.ax.plot(x_vals, y_pos_margin, linestyle="--", linewidth=1)
            self.ax.plot(x_vals, y_neg_margin, linestyle="--", linewidth=1)
            
        else:
            # vertical boundary
            x_line = -b / w[0]
            self.ax.plot([x_line, x_line], [y_min, y_max], linewidth=2, label="decision boundary")
                    
        # --- Styling ---
        self.ax.set_xlim(x_min, x_max)
        self.ax.set_ylim(y_min, y_max)
        self.ax.set_title("2D Gaussian + SVM")
        self.ax.set_xlabel("x")
        self.ax.set_ylabel("y")
        self.ax.grid(True)
        self.ax.legend()

        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

    def clear(self):
        self.ax.cla()
        self.ax.set_title("2D Gaussian + SVM")
        self.ax.set_xlabel("x")
        self.ax.set_ylabel("y")
        self.ax.grid(True)

        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()