""" regkernel.py - Regularised kernel regression """
# %%
import matplotlib.pyplot as plt
import numpy as np

# --- Example data (1D) ---
# x = np.array([[0.05, 0.2, 0.5, 0.75, 1.]]).T
# y = np.array([[0.4, 0.2, 0.6, 0.7, 1.]]).T

# n = x.shape[0]
# p = 1                  # regularisation parameter, between 0 and 1
# ngamma = (1-p)/p       # derived penalty weight: p->1 means ngamma->0 (less penalty)

# m = 1                  # number of unpenalised basis functions

# --- Example kernel: polynomial features up to degree 3 ---
# k(x1,x2) = x1*x2 + (x1*x2)^2 + (x1*x2)^3
# this corresponds to a feature map phi(x) = [x, x^2, x^3]
# def k(x1, x2):
#     return np.ndarray.item(x1*x2 + x1*x1*x2*x2 + (x1**3)*(x2**3))

# --- Unpenalised basis functions ---
# q is a list of functions that we include in the model but DON'T regularise
# e.g. q=[1] means constants are free, q=[1, x] means linear part is free
# def q1(x):
#     return 1
# q = [q1]

# --- Training function ---
# extends the unregularised version with:
#   - ngamma * K term: penalises complexity of the kernel part (RKHS norm)
#   - Q matrix: evaluates unpenalised basis functions q at training points, Q[i,j] = q_j(x_i)
#
# solves the block system:
# [ K K^T + ngamma*K    K Q ] [alpha]   [K  ]
# [     Q^T K^T        Q^TQ ] [  d  ] = [Q^T] y
#
# returns [alpha; d] where alpha are kernel weights and d are coefficients for q
def kernel_train(k, m, q, ngamma, n, x, y):
    # Gram matrix, same as unregularised
    K = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            K[i, j] = k(x[i], x[j])
    # Q matrix: unpenalised basis functions evaluated at training points
    Q = np.zeros((n, m))
    for i in range(n):
        for j in range(m):
            Q[i, j] = q[j](x[i])
    # assemble the block system and solve
    M1 = np.hstack((K @ K.T + (ngamma * K), K @ Q))
    M2 = np.hstack((Q.T @ K.T, Q.T @ Q))
    M = np.vstack((M1, M2))
    c = np.vstack((K, Q.T)) @ y
    ad = np.linalg.solve(M, c)
    return ad

### --- Prediction (plotting the line) ---
# xx = np.arange(0,1+0.01,0.01).reshape(-1,1)
# N = np.shape(xx)[0]

# g = np.zeros_like(xx)
# Qx = np.zeros((N,m))
# for i in range(N):
#     for j in range(m):
#         Qx[i,j] = q[j](xx[i])

# Kx = np.zeros((n,N))
# for i in range(n):
#     for j in range(N):
#         Kx[i,j] = k(x[i], xx[j])
# ad = kernel_train(k, m, q, ngamma, n, x, y)

# prediction: f(x*) = Kx^T @ alpha + Qx @ d
# i.e. kernel part (regularised) + unpenalised basis part
# g = g + np.hstack((Kx.T, Qx)) @ ad

# plt.ylim((0,1.15))
# plt.plot(xx, g, label = 'p = {}'.format(p), linewidth = 2)
# plt.plot(x,y, 'b.', markersize=15)
# plt.xlabel('$x$')
# plt.ylabel('$y$')
# plt.legend()
