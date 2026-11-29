
import torch
import torch.nn as nn


class NeuralNetwork(nn.Module):

    def __init__(self, input_size, hidden_sizes, output_size):

        super(NeuralNetwork, self).__init__()

        layers = []

        previous_size = input_size

        # Create hidden layers
        for hidden_size in hidden_sizes:

            layers.append(
                nn.Linear(previous_size, hidden_size)
            )

            layers.append(nn.Tanh())

            previous_size = hidden_size

        # Create output layer
        layers.append(
            nn.Linear(previous_size, output_size)
        )

        self.network = nn.Sequential(*layers)

    def forward(self, x):

        return self.network(x)


# Function to count trainable parameters
def count_parameters(model):

    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
