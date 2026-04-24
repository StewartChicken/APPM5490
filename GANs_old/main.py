
import numpy as np


def main():
    
    while True:
        try:
            # Prompt user
            user_input = input("GANs>> ").strip()

            # Quit condition
            if user_input.lower() in ["q", "quit", "exit"]:
                print("Exiting GANs CLI...")
                break

            # Ignore empty input
            if not user_input:
                continue
            

            # Echo
            print(user_input)

        except KeyboardInterrupt:
            print("Interrupted. Type 'q' to quit.")
        except EOFError:
            print("EOF received. Exiting.")
            break


if __name__ == "__main__":
    main()