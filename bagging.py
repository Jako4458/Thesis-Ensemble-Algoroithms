import numpy as np
import warnings

from datasampler import random_sample
from ensemble_method import EnsembleMethod

class BaggingClassifier(EnsembleMethod):
    
    def __init__(self, weak_learner, n_estimators=3, frac=0.75, model=None):
        """
        as bagging is a majority vote it should have odd number of estimators
        """
        if (n_estimators%2 == 0): warnings.warn("n_estimators should be odd to avoid ties!")

        super().__init__(weak_learner, n_estimators)
        if not (model is None):
            self.models = model.models
        
        n_samples = n_estimators - len(self.models) 

        self.sample_alg = lambda X,y : random_sample(X,y, n_samples=n_samples, frac=frac, disjoint=False)

    def fit(self, X, y, training_X=None, training_y=None, verbose=None):

        for sample_X,sample_y in self.sample_alg(X, y):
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
        predictions = np.zeros(X.shape[0]) # rows 
        # get predictions from all models
        for model in self.models:
            predictions += model.predict(X)
        
        return np.sign(predictions)


################################################
    
class SingleDT(BaggingClassifier):
    def __init__(self, weak_learner, *args, **kwargs):
        super().__init__(weak_learner, n_estimators=1, frac=1.0, model=None)

################################################

class RandomForest(BaggingClassifier):

    def __init__(self, weak_learner, n_estimators, max_features="log2", **kwargs):
        super().__init__(weak_learner, n_estimators)
        self.weak_learner = lambda : weak_learner().set_params(max_features=max_features)

################################################

class SinglePerceptron(BaggingClassifier):
    def __init__(self, *args, **kwargs):
        from sklearn.linear_model import Perceptron
        super().__init__(Perceptron, n_estimators=1, model=None)



