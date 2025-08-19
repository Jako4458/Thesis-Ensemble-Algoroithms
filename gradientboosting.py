
import numpy as np

from datasampler import random_sample
from ensemble_method import EnsembleMethod


#####################################################################################

class GradientBoostClassifier(EnsembleMethod):
    
    def __init__(self, weak_learner, n_estimators=3, model=None):
        super().__init__(weak_learner, n_estimators)

        if model is None:
            self.scores = []
            self.exp_losses = []
            self.alphas = []
        else:
            self.scores = model.scores
            self.exp_losses = model.exp_losses
            self.alphas = model.alphas

        self.n_samples = n_estimators - len(self.models)

        self.sample_alg = lambda X,y : next(random_sample(X,y, n_samples=self.n_samples, frac=1, disjoint=False)) 

    def fit(self, X, y, training_X=None, training_y=None, verbose=False):
        X, y = self.sample_alg(X, y) 

        if (self.models is None):
            model = self.weak_learner()
            model.fit(X, y)
            self.models.append(model)
            self.alphas.append(1)
            self.scores.append(self.score(X, y))
            
        alpha = 0.1
        for _ in range(self.n_samples):
            err = y - self.output(X)
            model = self.weak_learner()
            model.fit(X, err)
            self.models.append(model)
            self.alphas.append(alpha)

            self.scores.append(self.score(X, y))
            
        super().fit(training_X, training_y, verbose)
        return self.scores, self.exp_losses

    def output(self, X):
        predictions = np.zeros(X.shape[0]) # rows 
        # get predictions from all models
        for alpha, model in zip(self.alphas, self.models):
            predictions += alpha * model.predict(X)
        
        return predictions
        

    def predict(self, X):
        """
        works only on odd number of estimators
        Args:
            X - np array
        returns:
            np array of predicted classes
        """
        return np.sign(self.output(X))
    