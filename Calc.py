import numpy as np

from hw1 import preprocess

X = np.array([
    [1, -1],
    [1, -1],
    [1, 1],
    [1, 2]
])

XtX = np.array([[4,1],[1,7]])
XtX_inverse = np.linalg.inv(XtX)
Xtransposed = np.array([[1,1,1,1],[-1,-1,1,2]])
y = np.array([[-1],[1],[2],[3]])
Theta = XtX_inverse @ Xtransposed @ y
print(Theta)

Theta_transposed = np.transpose(Theta)
y_pred = X @ Theta
loss = np.sum((y_pred - y)**2)
print(loss)

# X: 1 feature across 5 samples (as a column vector)
X = np.array([[1.0],
              [2.0],
              [3.0],
              [4.0],
              [5.0]])

# y: target values
y = np.array([10.0, 12.0, 14.0, 16.0, 18.0])

X_std,Y_std = preprocess(X, y)

