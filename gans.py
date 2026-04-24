
import numpy as np
import shlex
from gaussian2d import Gaussian2D
from svm2d import LinearSVM2D
from visualizer import Visualizer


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

# Create sample data
def make_binary_dataset(true_dist, generator, n):
    X_a = true_dist.sample(n)
    X_b = generator.sample(n)

    X = np.vstack([X_a, X_b])
    y = np.hstack([
        np.ones(n), # True dist
        -np.ones(n) # Gen. dist
    ])

    return X, y

# Returns a new Generator mean after one full round of the game
def update_generator_mean():
    
    # Samples for Discriminator update
    T_samples = np.vstack([np.atleast_2d(T.sample(svm_samples))])
    G_samples = np.vstack([np.atleast_2d(G.sample(svm_samples))])

    X = np.vstack([T_samples, G_samples])
    y = np.hstack([
        np.ones(T_samples.shape[0]), # +1 for true samples
        -np.ones(G_samples.shape[0]) # -1 for generated samples
    ])

    # Discriminator update 
    svm.fit(X, y)

    probe_samples = G.sample(gen_samples)
    prediction = svm.predict(probe_samples)

    # Samples that fooled the Discriminator
    accepted_samples = probe_samples[prediction == 1]

    if len(accepted_samples) > 0:
        centroid = accepted_samples.mean(axis=0)
    else:
        centroid = None

    # Update Generator mean
    if centroid is not None:
        return np.round(0.5 * (np.asarray(G_mean) + centroid), 2).tolist()
    else:
        return np.round(G_mean, 2).tolist()

T_mean = [-5, -5] # True distribution mean
G_mean = [5, 5] # Generator initial mean
cov = [[10, 0], [0, 10]] # Both distributions share the same covariance

T = Gaussian2D(mean=T_mean, cov=cov) # True dist
G = Gaussian2D(mean=G_mean, cov=cov) # Generated dist
svm = LinearSVM2D() # Discriminator
visual = Visualizer()

svm_samples = 20 # Number of samples the discriminator uses to fit
gen_samples = 20 # Number of samples the generator uses to update its mean

# To track the movement of the generator
G_mean_history = [G_mean]

def main():

    # CLI User Prompts
    print("=== GANs CLI ===")
    print("Enter commands below")
    print("Type 'q' to quit\n")

    # Initial state
    X, y = make_binary_dataset(T, G, svm_samples)
    svm.fit(X, y)
    w, b = svm.get_line_coefficients()
    visual.update(X, y, w, b, T_mean, G_mean)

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

            if cmd == "update":
                G_mean = update_generator_mean()

            elif cmd == "reset":
                visual.clear()
                X, y = make_binary_dataset(T, G, svm_samples)
                svm.fit(X, y)
                w, b = svm.get_line_coefficients()
                visual.update(X, y, w, b, T_mean, G_mean)
            else:
                print(cmd) # Echo

        except KeyboardInterrupt:
            print("\n[INFO] Interrupted. Type 'q' to quit.")
        except EOFError:
            print("\n[INFO] EOF received. Exiting.")
            break

if __name__ == "__main__":
    main()