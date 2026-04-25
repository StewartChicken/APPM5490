
import numpy as np
import shlex
from gaussian2d import Gaussian2D # For generator and true dist
from svm2d import LinearSVM2D   # For discriminator
from visualizer_web import Visualizer

# CLI input
def parse_user_input(user_input):
    parts = shlex.split(user_input) # Space-delimited

    cmd = parts[0]  
    data = None
    
    # Set data for 'sample' cmd
    if(cmd == "sample"):
        if(len(parts) > 1):
            data = parts[1]
        else:
            data = 1
    
    return cmd, data

def make_binary_dataset(true_dist, generator, n):
    X_a = true_dist.sample(n)
    X_b = generator.sample(n)

    X = np.vstack([X_a, X_b])
    y = np.hstack([
        np.ones(n), # True dist
        -np.ones(n) # Gen. dist
    ])

    return X, y


def main():

    # Parameters
    T_mean = [-5, -5] # True dist. mean
    G_mean = [5, 5] # Generator mean
    cov = [[15, 0], [0, 15]] # Shared covariance

    T = Gaussian2D(mean=T_mean, cov=cov) # True distribution
    G = Gaussian2D(mean=G_mean, cov=cov) # Generator
    svm = LinearSVM2D() # Discriminator
    visual = Visualizer()

    T_samples = np.empty((0, 2)) # True data
    G_samples = np.empty((0, 2)) # Generated data

    # CLI User Prompts
    print("=== GANs CLI ===")
    print("Enter commands below")
    print("Type 'q' to quit\n")

    while True:
        try:
            # Prompt user
            user_input = input("GAN>> ").strip()

            # Quit condition
            if user_input.lower() in ["q", "quit", "exit"]:
                print("Exiting GAN CLI...")
                break

            # Ignore empty input
            if not user_input:
                continue
            
            cmd, data = parse_user_input(user_input)

            if cmd == "sample":
                num_samples = (int)(data)

                T_new = np.atleast_2d(T.sample(num_samples))
                G_new = np.atleast_2d(G.sample(num_samples))
                
                T_samples = np.vstack([T_samples, T_new])
                G_samples = np.vstack([G_samples, G_new])

                X = np.vstack([T_samples, G_samples])
                y = np.hstack([
                    np.ones(T_samples.shape[0]),
                    -np.ones(G_samples.shape[0])
                ])
                
                svm.fit(X, y)
                w, b = svm.get_line_coefficients()
                
                visual.update(X, y, w, b, T_mean, G_mean)
                
            if cmd == "reset":
                T_samples = np.empty((0, 2))
                G_samples = np.empty((0, 2))

                visual.clear()
                

            # Echo
            print(cmd)

        except KeyboardInterrupt:
            print("\n[INFO] Interrupted. Type 'q' to quit.")
        except EOFError:
            print("\n[INFO] EOF received. Exiting.")
            break


if __name__ == "__main__":
    main()