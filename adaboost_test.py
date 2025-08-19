from adaboost_classifier import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
import matplotlib.pyplot as plt

import dataset.generated
import dataset.wine
import dataset.plot

if __name__ == "__main__":
    X,y = dataset.generated.generate_gaussian()
    X,y = dataset.wine.get_wine_dataset()
    X = X[:, :1]
    weak_learner = lambda: DecisionTreeClassifier(max_depth=10)

    # dataset.plot.plot_dataset(X,y)
    print(X[:5])
    print(y[:5])
    plt.show()
    
    method = AdaBoostClassifier(weak_learner, n_estimators=1)

    scores, exp_losses = method.fit(X, y)
    print(scores[-1])
    

