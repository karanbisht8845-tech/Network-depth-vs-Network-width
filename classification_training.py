
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_circles
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from model import NeuralNetwork, count_parameters


# 1. Generate concentric circles dataset
X, y = make_circles(
    n_samples=2000,
    noise=0.10,
    factor=0.4,
    random_state=42
)


# 2. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# 3. Normalize features
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# 4. Convert into PyTorch tensors
X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)

y_train = torch.tensor(y_train, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)


# 5. Define architectures
architectures = {
    "Deep Network": [16, 16, 16, 16],
    "Wide Network": [179]
}


# 6. Training function
def train_model(hidden_sizes):

    torch.manual_seed(42)

    model = NeuralNetwork(
        input_size=2,
        hidden_sizes=hidden_sizes,
        output_size=2
    )

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.003
    )

    loss_history = []

    epochs = 1000

    for epoch in range(epochs):

        model.train()

        outputs = model(X_train)

        loss = criterion(outputs, y_train)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        loss_history.append(loss.item())

        if (epoch + 1) % 200 == 0:
            print(
                f"Epoch {epoch + 1}/{epochs}, "
                f"Loss: {loss.item():.5f}"
            )

    # Evaluate model
    model.eval()

    with torch.no_grad():

        train_output = model(X_train)
        test_output = model(X_test)

        train_prediction = torch.argmax(
            train_output, dim=1
        )

        test_prediction = torch.argmax(
            test_output, dim=1
        )

        train_accuracy = (
            (train_prediction == y_train)
            .float().mean().item() * 100
        )

        test_accuracy = (
            (test_prediction == y_test)
            .float().mean().item() * 100
        )

    return (
        model,
        loss_history,
        train_accuracy,
        test_accuracy
    )


# 7. Train both networks
results = {}

for name, hidden_sizes in architectures.items():

    print("\nTraining:", name)

    model, history, train_acc, test_acc = train_model(
        hidden_sizes
    )

    print("Parameters:", count_parameters(model))
    print("Training Accuracy:", round(train_acc, 2), "%")
    print("Testing Accuracy:", round(test_acc, 2), "%")

    results[name] = (model, history)


# 8. Plot training loss
plt.figure(figsize=(10, 5))

for name, (model, history) in results.items():

    plt.plot(history, label=name)

plt.title("Deep vs Wide - Classification Loss")
plt.xlabel("Epochs")
plt.ylabel("Cross Entropy Loss")
plt.legend()
plt.grid(True)
plt.savefig("classification_loss.png", dpi=300)
plt.show()


# 9. Plot decision boundaries
x_min, x_max = X_train[:, 0].min().item() - 0.5, X_train[:, 0].max().item() + 0.5
y_min, y_max = X_train[:, 1].min().item() - 0.5, X_train[:, 1].max().item() + 0.5

xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 250),
    np.linspace(y_min, y_max, 250)
)

grid = torch.tensor(
    np.c_[xx.ravel(), yy.ravel()],
    dtype=torch.float32
)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, (name, (model, history)) in zip(
    axes, results.items()
):

    model.eval()

    with torch.no_grad():
        predictions = model(grid)
        classes = torch.argmax(predictions, dim=1)

    classes = classes.numpy().reshape(xx.shape)

    ax.contourf(
        xx, yy, classes,
        alpha=0.35,
        cmap="coolwarm"
    )

    ax.scatter(
        X_train[:, 0].numpy(),
        X_train[:, 1].numpy(),
        c=y_train.numpy(),
        cmap="coolwarm",
        edgecolors="black",
        s=12
    )

    ax.set_title(name)
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")

plt.suptitle("Decision Boundary: Deep vs Wide")
plt.tight_layout()
plt.savefig("classification_boundaries.png", dpi=300)
plt.show()
