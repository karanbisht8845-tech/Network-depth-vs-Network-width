
import numpy as np
import matplotlib.pyplot as plt


# Generate input values
X = np.linspace(-1, 1, 1000)

# Generate a complex mathematical function
y = (
    np.sin(2 * np.pi * X)
    + 0.5 * np.cos(5 * np.pi * X)
    + 0.2 * np.sin(11 * np.pi * X)
)

# Plot the dataset
plt.figure(figsize=(10, 5))

plt.plot(X, y, label="Target Function")

plt.xlabel("Input (x)")
plt.ylabel("Output (y)")

plt.title("Complex Function Approximation Dataset")

plt.legend()
plt.grid(True)

plt.savefig("function_approximation_dataset.png", dpi=300)
plt.show()

# Display dataset information
print("Total samples:", len(X))
print("Input shape:", X.shape)
print("Output shape:", y.shape)
