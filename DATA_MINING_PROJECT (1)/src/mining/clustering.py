from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


class ClusteringModel:

    def __init__(self, n_clusters=3):
        self.n_clusters = n_clusters
        self.model = KMeans(
            n_clusters=self.n_clusters,
            random_state=42,
            n_init=10
        )

    def cluster(self, X):

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        labels = self.model.fit_predict(X_scaled)

        return labels