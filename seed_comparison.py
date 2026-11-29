
import torch
import torch.nn as nn
import numpy as np

from sklearn.datasets import make_circles
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from model import NeuralNetwork, count_parameters


# Generate dataset
X, y = make_circles(
    n_samples=2000,
    noise=0.10,
    factor=0.4,
    random_state=42
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Normalize data
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Convert to tensors
X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)

y_train = torch.tensor(y_train, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)


architectures = {
    "Deep Network": [16, 16, 16, 16],
    "Wide Network": [179]
}

seeds = [10, 20, 30, 40, 50]

results = {}

for name, hidden_sizes in architectures.items():

    accuracies = []

    print("\n", name)

    for seed in seeds:

        torch.manual_seed(seed)
        np.random.seed(seed)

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

        for epoch in range(1000):

            model.train()

            outputs = model(X_train)
            loss = criterion(outputs, y_train)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # Test evaluation
        model.eval()

        with torch.no_grad():

            predictions = model(X_test)
            predicted_classes = torch.argmax(
                predictions, dim=1
            )

            accuracy = (
                (predicted_classes == y_test)
                .float().mean().item() * 100
            )

        accuracies.append(accuracy)

        print(
            f"Seed {seed}: "
            f"Test accuracy = {accuracy:.2f}%"
        )

    mean_accuracy = np.mean(accuracies)
    std_accuracy = np.std(accuracies)

    results[name] = (mean_accuracy, std_accuracy)

    print("Average accuracy:", round(mean_accuracy, 2), "%")
    print("Standard deviation:", round(std_accuracy, 2), "%")


print("\nFINAL COMPARISON")

for name, (mean, std) in results.items():

    print(
        f"{name}: {mean:.2f}% "
        f"+/- {std:.2f}%"
    )
