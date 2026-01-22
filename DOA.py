import numpy as np
import time


def DOA(X, obj_func, lb, ub, Max_iter):
    # Doll maker Optimization Algorithm (DOA)
    N, dim = X.shape

    F = np.apply_along_axis(obj_func, 1, X)
    best_idx = np.argmin(F)
    X_best = X[best_idx].copy()
    F_best = F[best_idx]
    Convergence = np.zeros(Max_iter)
    ct = time.time()
    for t in range(1, Max_iter + 1):
        for i in range(N):
            # Exploration phase (Pattern design & sewing) — [Equation (2)]
            P = X_best.copy()           # Select best pattern
            I = np.random.choice([1, 2])  # Switch factor: explores multiple sewing techniques
            r = np.random.rand(dim)     # Random scaling vector
            X_P1 = X[i] + r * (P - I * X[i])  # Update rule [Equation (2)]

            # Boundary handling
            X_P1 = np.clip(X_P1, lb[i], ub[i])

            # Evaluate and accept if better
            F_P1 = obj_func(X_P1)
            if F_P1 <= F[i]:
                X[i] = X_P1
                F[i] = F_P1

            # Exploitation phase (Beautifying) — [Equation (3)]
            r2 = np.random.rand(dim)
            X_P2 = X[i] + (1 - 2 * r2) * ((ub[i] - lb[i]) / t)  # Shrinks over time — [Equation (3)]
            X_P2 = np.clip(X_P2, lb[i], ub[i])

            # Evaluate and accept if better
            F_P2 = obj_func(X_P2)
            if F_P2 <= F[i]:
                X[i] = X_P2
                F[i] = F_P2

        # Update global best — [Equation (4)]
        best_idx = np.argmin(F)
        if F[best_idx] < F_best:
            F_best = F[best_idx]
            X_best = X[best_idx].copy()
        Convergence[t - 1] = F_best
    ct = time.time() - ct
    return F_best, Convergence, X_best, ct
