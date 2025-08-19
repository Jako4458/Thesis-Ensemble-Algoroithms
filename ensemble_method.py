import numpy as np

from datasampler import random_sample

class EnsembleMethod():

    def __init__(self, weak_learner ,n_estimators=2, sample_alg=None):
        self.models = []
        self.weak_learner = weak_learner
        self.n_estimators = n_estimators
        self.sample_alg = sample_alg
        
        if sample_alg is None:
            self.sample_alg = lambda X,y : random_sample(X,y, n_samples=self.n_estimators, disjoint=True)

    def fit(self, testing_X, testing_y, verbose=False):
        if verbose:
            print(f"__{self.__class__.__name__}__")
            print(f"n_estimators:{self.n_estimators}")
            print(f"Weak_learner - max_depth:", self.weak_learner().max_depth)
            print("Score:", self.score(testing_X, testing_y))
            print("Exp loss:", self.exp_loss(testing_X, testing_y), end="\n\n")
    
    def score(self, X, y):
        predictions = self.predict(X)

        correct = predictions == y
        accuracy = np.mean(correct)
        return accuracy
    
    def exp_loss(self, X, y):
        loss = None
        pred = self.predict(X)
        loss = np.exp(-y * pred).mean()
        return loss