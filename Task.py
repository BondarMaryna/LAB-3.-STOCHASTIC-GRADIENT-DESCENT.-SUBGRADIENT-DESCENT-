import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv("weight-height.csv")
X = data["Height"].values
y = data["Weight"].values
m = len(X)
A = np.column_stack((np.ones(m), X))
b = y
x0 = np.zeros(A.shape[1])

def calculate_objective(x, A, b):
    m = A.shape[0]
    return (1/(2*m))*np.linalg.norm(A@x - b)**2

def compute_gradient(x, A, b):
    m = A.shape[0]
    return (1/m)*A.T @ (A@x - b)

def gradient_descent(calculate_objective, compute_gradient, x0, gamma, A, b, max_iteration=10000, permissible_error=1e-4):
    x = x0.copy()
    values = []

    for k in range(max_iteration):
        values.append(calculate_objective(x, A, b))
        if np.linalg.norm(compute_gradient(x, A, b)) < permissible_error:
            break
        x = x - gamma * compute_gradient(x, A, b)

    return x, values


def stochastic_gradient_descent(x0, gamma, A, b, epochs=10):
    x = x0.copy()
    m = A.shape[0]

    for _ in range(epochs):
        for _ in range(m):
            i = np.random.randint(m)
            Ai = A[i]
            bi = b[i]
            grad = Ai * (Ai@x - bi)
            x = x - gamma * grad

    return x


def calculate_objective_mae(x, A, b):
    m = A.shape[0]
    return (1/m) * np.sum(np.abs(A@x - b))

def compute_subgradient(x, A, b):
    m = A.shape[0]
    errors = A@x - b
    subgradient = np.zeros_like(x)

    for i in range(m):
        if errors[i] > 0:
            subgradient += A[i]
        elif errors[i] < 0:
            subgradient -= A[i]

    return subgradient/m


def subgradient_descent(x0, gamma, A, b, max_iteration=10000):
    x = x0.copy()

    for _ in range(max_iteration):
        grad = compute_subgradient(x, A, b)
        x = x - gamma * grad

    return x


def stochastic_subgradient_descent(x0, gamma, A, b, epochs=10):
    x = x0.copy()
    m = A.shape[0]

    for _ in range(epochs):
        for _ in range(m):
            i = np.random.randint(m)
            Ai = A[i]
            bi = b[i]
            error = Ai@x - bi

            if error > 0:
                grad = Ai
            elif error < 0:
                grad = -Ai
            else:
                grad = np.zeros_like(x)
            x = x - gamma * grad

    return x

gamma = 0.0001

x_gd, _ = gradient_descent(calculate_objective, compute_gradient, x0, gamma, A, b)
x_sgd = stochastic_gradient_descent(x0, gamma, A, b)
x_mae = subgradient_descent(x0, gamma, A, b)
x_smae = stochastic_subgradient_descent(x0, gamma, A, b)

plt.scatter(X, y, alpha=0.3)

x_line = np.linspace(min(X), max(X), 100)
A_line = np.column_stack((np.ones(len(x_line)), x_line))

plt.plot(x_line, A_line@x_gd, label="Gradient Descent (MSE)")
plt.plot(x_line, A_line@x_sgd, label="Stochastic Gradient Descent (MSE)")
plt.plot(x_line, A_line@x_mae, label="Subgradient Descent (MAE)")
plt.plot(x_line, A_line@x_smae, label="Stochastic Subgradient Descent (MAE)")
plt.legend()
plt.show()