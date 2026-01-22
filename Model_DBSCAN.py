import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, adjusted_rand_score, accuracy_score
from Classificaltion_Evaluation import evaluate_error


def Model_DBSCAN(trainX, trainY, testX, testY, SPE=None, eps=None, min_samples=None):
    # Model_DBSCAN: Density-Based Spatial Clustering of Applications with Noise (DBSCAN)
    print(" Model: DBSCAN (Density-Based Spatial Clustering of Applications with Noise)")

    if eps is None:
        eps = 0.5
    if min_samples is None:
        min_samples = 5

    # Preprocessing: Flatten and scale
    X_train = trainX.reshape(trainX.shape[0], -1)
    X_test = testX.reshape(testX.shape[0], -1)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train DBSCAN model
    dbscan = DBSCAN(eps=eps, min_samples=min_samples, metric='euclidean')
    dbscan.fit(X_train_scaled)

    # DBSCAN doesn’t have a predict() method — we label test data by nearest training cluster centers
    from sklearn.neighbors import NearestNeighbors
    core_samples = dbscan.components_
    core_labels = dbscan.labels_[dbscan.core_sample_indices_]
    if len(core_samples) == 0:
        pred = np.full(shape=(X_test_scaled.shape[0],), fill_value=-1)
    else:
        neigh = NearestNeighbors(n_neighbors=1)
        neigh.fit(core_samples)
        _, indices = neigh.kneighbors(X_test_scaled)
        pred = core_labels[indices.flatten()]

    # pred = np.where(pred == -1, np.max(pred) + 1, pred)
    pred = np.asarray(pred)
    Eval = evaluate_error(testY, pred)
    return Eval, pred

