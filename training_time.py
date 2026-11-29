
import torch
import torch.nn as nn
import numpy as np
import time

from sklearn.datasets import make_circles
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from model import NeuralNetwork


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

# Normalize
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)

X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)


architectures = {
    "Deep Network": [16, 16, 16, 16],
    "Wide Network": [179]
}

for name, hidden_sizes in architectures.items():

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

    start_time = time.perf_counter()

    for epoch in range(1000):

        outputs = model(X_train)
        loss = criterion(outputs, y_train)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    end_time = time.perf_counter()

    elapsed_time = end_time - start_time

    print("\n", name)
    print("Training time:", round(elapsed_time, 3), "seconds")
