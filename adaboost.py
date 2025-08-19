import numpy as np

from datasampler import random_sample
from ensemble_method import EnsembleMethod


#####################################################################################

class AdaBoostClassifier(EnsembleMethod):
    
    def __init__(self, weak_learner, n_estimators=3, model=None):
        super().__init__(weak_learner, n_estimators)
        self.model = model

        if model is None:
            self.scores = []
            self.exp_losses = []
            self.alphas = []
            self.weights = []
        else:
            self.models = model.models
            self.scores = model.scores
            self.exp_losses = model.exp_losses
            self.alphas = model.alphas
            self.weights = model.weights
        
        self.n_samples = n_estimators - len(self.models)

        # self.sample_alg = lambda X,y : (X,y) 
        self.sample_alg = lambda X,y : next(random_sample(X,y, n_samples=self.n_samples, frac=1, disjoint=False)) # fraction of 1 for just randomization no sampling - next() as it has size 1 and is not looped

    def fit(self, X, y, training_X=None, training_y=None, verbose=None):
        X, y = self.sample_alg(X, y) 

        if self.model is None:
            self.weights = np.full(X.shape[0], (1/X.shape[0]))
            
        for _ in range(self.n_samples):

            model = self.weak_learner()
            model.fit(X, y, sample_weight=self.weights)

            new_predictions = model.predict(X)
            # print({
            #     "1": len([i for i in new_predictions if i == 1]),
            #     "0": len([i for i in new_predictions if i == 0]),
            #     "-1": len([i for i in new_predictions if i == -1]),
            # })
            wrong_predictions = (new_predictions != y)

            # loop over weights and sum the weights of wrong predictions
            err_t = sum(self.weights * wrong_predictions) / sum(self.weights)
            # print(err_t)
            err_t = max(1e-10, err_t) # trying to fix NAN with "alpha_t = inf" for perfect prediction

            alpha_t = (0.5) * np.log((1-err_t)/err_t)

            self.weights *= np.exp(-alpha_t * y * new_predictions)
            self.weights /= np.sum(self.weights)
            # print(self.weights)

            self.models.append(model)
            self.alphas.append(alpha_t)

            self.scores.append(self.score(X,y))
            self.exp_losses.append(self.exp_loss(X,y))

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
    
    