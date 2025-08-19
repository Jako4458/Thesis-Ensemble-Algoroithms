import numpy as np
import warnings
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from datasampler import random_sample
from ensemble_method import EnsembleMethod

class ClusterBaggingClassifier(EnsembleMethod):
    
    def __init__(self, weak_learner, n_estimators=3, *args, **kwargs):
        """
        as bagging is a majority vote it should have odd number of estimators
        """
        if (n_estimators%2 == 0): warnings.warn("n_estimators should be odd to avoid ties!")

        super().__init__(weak_learner, n_estimators)
        # self.sample_alg = lambda X,y : random_sample(X,y, n_samples=n_estimators, frac=1, disjoint=False)
        # self.clustering = KMeans(n_clusters=n_estimators, random_state=0)
        # self.clustering = make_pipeline(KMeans(n_clusters=n_estimators, random_state=0, n_init="auto"))
        self.clustering = make_pipeline(KMeans(n_clusters=n_estimators, random_state=0,n_init=10))
        # self.clustering = make_pipeline(StandardScaler(), KMeans(n_clusters=n_estimators, random_state=0, n_init="auto"))
        

    def fit(self, X, y, training_X=None, training_y=None, verbose=None):
        self.clustering.fit(X)
        cluster_assignments = []

        for cluster in set(self.clustering[-1].labels_):
            cluster_assignments.append([i for i in range(len(X)) if self.clustering[-1].labels_[i] == cluster])


        for indecies in cluster_assignments:
            sample_X, sample_y = X[indecies], y[indecies]
            model = self.weak_learner()
            model.fit(sample_X, sample_y)

            self.models.append(model)
        
        super().fit(training_X, training_y, verbose)

        # return self.score(X, y), self.exp_loss(X, y)

    def predict(self, X):
        """
        works only on odd number of estimators
        Args:
            X (df /np array)
        returns:
            np array of predicted classes
        """

        def calculate_normalized_distances(X, centroids):
            distances = np.sqrt(((X[:, np.newaxis] - centroids) ** 2).sum(axis=2))
            total_distances = distances.sum(axis=1, keepdims=True)
            normalized_distances = distances #/ total_distances
            return normalized_distances

            # max_indicator_distances = np.zeros_like(normalized_distances)
        
            # # For each row, find the index of the maximum value and set it to 1
            # max_indices = np.argmax(normalized_distances, axis=1)
            # for i, max_index in enumerate(max_indices):
            #     max_indicator_distances[i, max_index] = 1

            # return max_indicator_distances
        
        predictions = np.zeros(X.shape[0]) # rows 
        # get predictions from all models
        weights = 1/((calculate_normalized_distances(X, self.clustering[-1].cluster_centers_))*2)
        # weights = calculate_normalized_distances(X, self.clustering.cluster_centers_)
        for i in range(len(self.models)):
            # predictions += self.models[i].predict(X)
            predictions += weights[:, i] * self.models[i].predict(X)
        
        return np.sign(predictions)