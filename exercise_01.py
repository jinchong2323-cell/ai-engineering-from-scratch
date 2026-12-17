import numpy as np

rng = np.random.RandomState(42)
X = rng.randn(150, 4)
y = np.array([0] * 50 + [1] * 50 + [2] * 50)

idx = rng.permutation(len(X))
X, y = X[idx], y[idx]

n = len(X)
train_end = int(0.70 * n)
val_end = int(0.85 * n)

X_train, y_train = X[:train_end], y[:train_end]
X_val, y_val = X[train_end:val_end], y[train_end:val_end]
X_test, y_test = X[val_end:], y[val_end:]

print(f"Total: {n} | Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")
