import numpy as np
import time


# Position update is done at line 57
def PROPOSED(X, fitness, lowerbound, upperbound, Max_iterations):
    # Improved Skill Optimization Algorithm (SOA)
    SearchAgents, dimension = X.shape
    lowerbound = np.ones(dimension) * lowerbound
    upperbound = np.ones(dimension) * upperbound

    # Initialize
    fit = np.array([fitness(ind) for ind in X])

    # Initialize best solution
    best = np.min(fit)
    blocation = np.argmin(fit)
    Xbest = X[blocation, :].copy()
    fbest = best
    SOA_curve = np.zeros((Max_iterations))
    ct = time.time()
    for t in range(1, Max_iterations + 1):
        # Update population
        for i in range(SearchAgents):
            K = np.where(fit < fit[i])[0]
            if K.size != 0:
                KK = np.random.choice(K)
            else:
                KK = i
            expert = X[KK, :]

            if np.random.rand() < 0.5:
                I = int(np.round(1 + np.random.rand()))
                RAND = np.random.rand()
            else:
                I = np.round(1 + np.random.rand(dimension)).astype(int)
                RAND = np.random.rand(dimension)

            X_P1 = X[i, :] + RAND * (expert - I * X[i, :])
            X_P1 = np.clip(X_P1, lowerbound[i], upperbound[i])

            F_P1 = fitness(X_P1)
            if F_P1 < fit[i]:
                X[i, :] = X_P1
                fit[i] = F_P1

        # Phase 2: Exploitation
        for i in range(SearchAgents):
            if np.random.rand() < 0.5:
                X_P2 = X[i, :] + ((1 - 2 * np.random.rand(dimension)) / t) * X[i, :]
                X_P2 = np.clip(X_P2, lowerbound[i], upperbound[i])
            else:
                # r = np.random.rand()
                r = (fit[i] - np.min(fit)) / (fit[i] + np.max(fit))
                temp_lb = lowerbound[i] / t
                temp_ub = upperbound[i] / t
                X_P2 = X[i, :] + temp_lb + r * (temp_ub - temp_lb)
                X_P2 = np.clip(X_P2, temp_lb, temp_ub)
                X_P2 = np.clip(X_P2, lowerbound[i], upperbound[i])

            F_P2 = fitness(X_P2)
            if F_P2 < fit[i]:
                X[i, :] = X_P2
                fit[i] = F_P2

        # Update best solution
        best = np.min(fit)
        blocation = np.argmin(fit)
        if best < fbest:
            fbest = best
            Xbest = X[blocation, :].copy()
        SOA_curve[t - 1] = fbest
    ct = time.time() - ct
    return fbest, SOA_curve, Xbest, ct

