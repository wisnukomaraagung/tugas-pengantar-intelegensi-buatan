import numpy as np

# Fungsi aktivasi sigmoid
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# Turunan sigmoid
def sigmoid_derivative(x):
    return x * (1 - x)

# Data input (jam belajar, nilai tugas)
X = np.array([
    [2, 50],
    [3, 60],
    [4, 70],
    [5, 80],
    [6, 90]
])

# Normalisasi data
X = X / np.max(X, axis=0)

# Target output (0 = tidak lulus, 1 = lulus)
y = np.array([[0], [0], [1], [1], [1]])

# Inisialisasi bobot
np.random.seed(1)
weight_input_hidden = np.random.rand(2, 3)
weight_hidden_output = np.random.rand(3, 1)

# Learning rate
lr = 0.5

# Training ANN
for epoch in range(5000):
    # Feedforward
    hidden_layer_input = np.dot(X, weight_input_hidden)
    hidden_layer_output = sigmoid(hidden_layer_input)

    output_layer_input = np.dot(hidden_layer_output, weight_hidden_output)
    output = sigmoid(output_layer_input)

    # Error
    error = y - output

    # Backpropagation
    d_output = error * sigmoid_derivative(output)
    d_hidden = d_output.dot(weight_hidden_output.T) * sigmoid_derivative(hidden_layer_output)

    # Update bobot
    weight_hidden_output += hidden_layer_output.T.dot(d_output) * lr
    weight_input_hidden += X.T.dot(d_hidden) * lr

# Hasil prediksi
print("Hasil Prediksi:")
print(output.round(2))
