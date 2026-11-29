
import matplotlib.pyplot as plt

from sklearn.datasets import make_circles
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# Generate concentric circles dataset
X, y = make_circles(
    n_samples=2000,
    noise=0.08,
    factor=0.4,
    random_state=42
)


# Divide dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# Normalize input features
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# Display dataset information
print("Total samples:", len(X))
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

print("Training input shape:", X_train.shape)
print("Training output shape:", y_train.shape)


# Plot training dataset
plt.figure(figsize=(8, 6))

plt.scatter(
    X_train[:, 0],
    X_train[:, 1],
    c=y_train,
    cmap="coolwarm",
    edgecolors="black",
    s=20
)

plt.title("Concentric Circles Classification Dataset")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")

plt.grid(True)
plt.savefig("classification_dataset.png", dpi=300)
plt.show()

