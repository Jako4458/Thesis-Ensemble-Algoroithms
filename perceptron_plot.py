import builtins

import matplotlib.pyplot as plt

from bagging import SinglePerceptron

import dataset.generated

import dataset.plot
import datasampler
if __name__ == "__main__":
    DATASET = "gaussian"
    n_points = 10
    datasets = {
        "gaussian": dataset.generated.generate_gaussian(n_points, n_points),
        "spiral": dataset.generated.generate_spiral(n_points),
        "circle": dataset.generated.generate_circular(n_points),
    }
    
    original_X, original_y = datasets[DATASET] 

    training_data, validation_data, testing_data = datasampler.split_training_data(original_X, original_y, fracs=[0.8,0.1,0.1])

    X,y = training_data
    testing_X, testing_y = testing_data
    validation_X, validation_y = validation_data

    ###################################################################


    model = SinglePerceptron()
    model.fit(X,y)
            
    dataset.plot.plot_2d_boundaries(original_X, original_y, model)
    
    plt.show()