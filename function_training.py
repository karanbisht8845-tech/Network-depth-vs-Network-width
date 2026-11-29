
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from model import NeuralNetwork, count_parameters


# 1. Generate the function dataset
X = np.linspace(-1, 1, 1000)

y = (
    np.sin(2 * np.pi * X)
    + 0.5 * np.cos(5 * np.pi * X)
    + 0.2 * np.sin(11 * np.pi * X)
)


# 2. Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42
)


# 3. Convert NumPy arrays into PyTorch tensors
X_train = torch.tensor(
    X_train, dtype=torch.float32
).reshape(-1, 1)

X_test = torch.tensor(
    X_test, dtype=torch.float32
).reshape(-1, 1)

y_train = torch.tensor(
    y_train, dtype=torch.float32
).reshape(-1, 1)

y_test = torch.tensor(
    y_test, dtype=torch.float32
).reshape(-1, 1)


# 4. Define both architectures
architectures = {
    "Deep Network": [16, 16, 16, 16],
    "Wide Network": [288]
}


# 5. Function to train a network
def train_model(hidden_sizes):

    torch.manual_seed(42)

    model = NeuralNetwork(
        input_size=1,
        hidden_sizes=hidden_sizes,
        output_size=1
    )

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.003
    )

    loss_history = []

    epochs = 1500

    for epoch in range(epochs):

        model.train()

        predictions = model(X_train)

        loss = criterion(
            predictions,
            y_train
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        loss_history.append(loss.item())

        if (epoch + 1) % 300 == 0:
            print(
                f"Epoch {epoch + 1}/{epochs}, "
                f"Loss: {loss.item():.6f}"
            )

    # Evaluate the trained model
    model.eval()

    with torch.no_grad():

        train_predictions = model(X_train)
        test_predictions = model(X_test)

        train_mse = criterion(
            train_predictions, y_train
        ).item()

        test_mse = criterion(
            test_predictions, y_test
        ).item()

    return model, loss_history, train_mse, test_mse


# 6. Train both architectures
results = {}

for name, hidden_sizes in architectures.items():

    print("\nTraining:", name)

    model, history, train_mse, test_mse = train_model(
        hidden_sizes
    )

    print("Parameters:", count_parameters(model))
    print("Training MSE:", round(train_mse, 6))
    print("Testing MSE:", round(test_mse, 6))

    results[name] = (model, history)


# 7. Generate points for plotting the predictions
X_plot = torch.linspace(
    -1, 1, 1000
).reshape(-1, 1)

y_actual = (
    np.sin(2 * np.pi * X_plot.numpy())
    + 0.5 * np.cos(5 * np.pi * X_plot.numpy())
    + 0.2 * np.sin(11 * np.pi * X_plot.numpy())
)


# 8. Plot actual function and predictions
plt.figure(figsize=(12, 5))

plt.plot(
    X_plot.numpy(),
    y_actual,
    label="Actual Function",
    linewidth=2
)

for name, (model, history) in results.items():

    model.eval()

    with torch.no_grad():
        predicted = model(X_plot)

    plt.plot(
        X_plot.numpy(),
        predicted.numpy(),
        label=name
    )

plt.title("Deep vs Wide Network - Function Approximation")
plt.xlabel("Input (x)")
plt.ylabel("Output (y)")
plt.legend()
plt.grid(True)

plt.savefig(
    "function_approximation_comparison.png",
    dpi=300
)

plt.show()


# 9. Plot training loss
plt.figure(figsize=(10, 5))

for name, (model, history) in results.items():

    plt.plot(history, label=name)

plt.title("Training Loss Comparison")
plt.xlabel("Epochs")
plt.ylabel("Mean Squared Error")
plt.legend()
plt.grid(True)

plt.savefig(
    "function_training_loss.png",
    dpi=300
)

plt.show()
