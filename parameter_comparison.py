
from model import NeuralNetwork, count_parameters

# Deep architecture: four hidden layers
deep_architecture = [16, 16, 16, 16]

# Parameter-matched wide architectures
wide_function = [288]
wide_classification = [179]


# Function approximation models
deep_function = NeuralNetwork(
    input_size=1,
    hidden_sizes=deep_architecture,
    output_size=1
)

wide_function_model = NeuralNetwork(
    input_size=1,
    hidden_sizes=wide_function,
    output_size=1
)


# Classification models
deep_classification = NeuralNetwork(
    input_size=2,
    hidden_sizes=deep_architecture,
    output_size=2
)

wide_classification_model = NeuralNetwork(
    input_size=2,
    hidden_sizes=wide_classification,
    output_size=2
)


# Display results
print("FUNCTION APPROXIMATION")
print("----------------------")

print("Deep network:",
      count_parameters(deep_function))

print("Wide network:",
      count_parameters(wide_function_model))


print("\nCLASSIFICATION")
print("----------------------")

print("Deep network:",
      count_parameters(deep_classification))

print("Wide network:",
      count_parameters(wide_classification_model))
