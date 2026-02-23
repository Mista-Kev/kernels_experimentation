""" kernel.py - Unregularised kernel regression """
from genham import hammersley
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import cm
from numpy.linalg import norm

# --- Target function ---
# peaks is a classic test function (from MATLAB), has multiple bumps and valleys
# so it's a good challenge for regression — simple models won't capture it well
def peaks(x, y):
    z = (3*(1-x)**2 * np.exp(-(x**2) - (y+1)**2)
         - 10*(x/5 - x**3 - y**5) * np.exp(-x**2 - y**2)
         - 1/3 * np.exp(-(x+1)**2 - y**2))
    return z

# --- Generate training data ---
# n=20 training points using a Hammersley quasi-random sequence
# hammersley([2,3], n) gives n points in [0,1]^2 using bases 2 and 3
# we rescale to [-3, 3] to cover the interesting region of peaks
n = 20
x = -3 + 6*hammersley([2, 3], n)
z = peaks(x[:, 0], x[:, 1])  # true function values at training points

# --- Visualisation of ground truth ---
# dense grid for plotting the continuous surface
xx, yy = np.mgrid[-3:3:150j, -3:3:150j]
zz = peaks(xx, yy)

# contour plot
plt.contour(xx, yy, zz, levels=50)

# 3D surface + scattered training points in black
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.plot_surface(xx, yy, zz, rstride=1, cstride=1, color='c', alpha=0.3, linewidth=0)
ax.scatter(x[:, 0], x[:, 1], z, color='k', s=20)
plt.show()

# --- Training function ---
# builds the Gram matrix K where K[i,j] = k(x_i, x_j)
# then solves: K K^T alpha = K y  =>  alpha = (K K^T)^{-1} K y
# this gives us the weights alpha so we can predict as f(x*) = sum_i alpha_i * k(x_i, x*)
def kernel_train(k, n, x, y):
    K = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            K[i, j] = k(x[i, :], x[j])
    alpha = np.linalg.solve(K @ K.T, K @ y)
    return K, alpha

# --- Gaussian (RBF) kernel ---
# measures similarity: close points -> ~1, far points -> ~0
# sig2 controls the width — smaller = more local, larger = smoother
sig2 = 0.3
def k(x, u):
    return np.exp(-0.5 * norm(x - u)**2 / sig2)

# train: get K and the weight vector alpha
K, alpha = kernel_train(k, n, x, z)

# --- Prediction on the grid ---
# for each grid point, compute its kernel similarity to every training point
# Kx[i,j] = k(x_i, grid_point_j), so Kx is n x N
N, = xx.flatten().shape
Kx = np.zeros((n, N))
for i in range(n):
    for j in range(N):
        Kx[i, j] = k(x[i, :], np.array([xx.flatten()[j], yy.flatten()[j]]))

# prediction is the weighted sum: g = Kx^T @ alpha
g = Kx.T @ alpha
dim = np.sqrt(N).astype(int)
yhat = g.reshape((dim, dim))
plt.contour(xx, yy, yhat, levels=50)
