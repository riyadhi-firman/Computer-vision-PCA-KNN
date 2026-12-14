"""Pipeline standardisasi, PCA, dan KNN."""
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_model(n_components=0.95, k=3):
    """Bangun pipeline PCA + KNN."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=n_components, random_state=42)),
        ("knn", KNeighborsClassifier(n_neighbors=k, weights="distance")),
    ])
