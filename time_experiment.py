import sys
import math
import builtins

import timeit

import json

import matplotlib.pyplot as plt
import numpy as np
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from datetime import datetime
from bagging import SingleDT, BaggingClassifier, RandomForest
from cluster_bagging import ClusterBaggingClassifier
from adaboost import AdaBoostClassifier
import dataset.boone
from gradientboosting import GradientBoostClassifier

import dataset.generated
import dataset.wine
import dataset.flight_delay
import dataset.higgs

import dataset.plot
import datasampler


if __name__ == "__main__":
    JSON = ""
    VERBOSE = True
    LOG_EXPERIMENT = True
    DATASET = "higgs"


    if not (JSON == ""):        
        data = None

        with open(f"experiments/{JSON}.json") as file:
            data = json.load(file)

        dataset.plot.plot_scatter(data)
        plt.show()
        exit()


    if (LOG_EXPERIMENT):
        orig_stdout = sys.stdout
        LOGPATH = fr'experiments/timed_{DATASET}'
        LOGFILE = open(f'{LOGPATH}.log', 'a')

        org_print = print
        print = lambda *args, **kwargs: builtins.print(*args, **{"flush": True, **kwargs})

        sys.stdout = LOGFILE

    datasets = {
        "gaussian": dataset.generated.generate_gaussian(),
        "spiral": dataset.generated.generate_spiral(),
        "circle": dataset.generated.generate_circular(),
        "wine": dataset.wine.get_wine_dataset(as_numpy=True),
        "flight": dataset.flight_delay.flight_delay(delay_threshold=45),
        "higgs": dataset.higgs.get_higgs_dataset(num_rows=200_000),
        "boone": dataset.boone.get_boone_dataset()
    }
    
    original_X, original_y = datasets[DATASET]
    # exit(0)

    training_data, validation_data, testing_data = datasampler.split_training_data(original_X, original_y, fracs=[0.8,0.1,0.1])

    X,y = training_data
    testing_X, testing_y = testing_data
    validation_X, validation_y = validation_data
    print("training_data[0].shape", training_data[0].shape)
    print("validation_data[0].shape", validation_data[0].shape)
    print("testing_data[0].shape", testing_data[0].shape, end="\n\n")
    # X = X[:, :1]
if __name__ == "__main__":
    # (max_depth, num_est, model)
    HIGGS_best_models = [(11, 1, SingleDT), (35, 257, BaggingClassifier), (35, 257, RandomForest), (7, 9, ClusterBaggingClassifier), (7, 257, AdaBoostClassifier), (7, 257, GradientBoostClassifier)]
    BooNE_best_models = [(11, 1, SingleDT), (35, 33, BaggingClassifier), (35, 257, RandomForest), (7, 33, ClusterBaggingClassifier), (11, 129, AdaBoostClassifier), (7, 257, GradientBoostClassifier)]

    # MODEL_LIST = [(1, 1, SingleDT), (3, 3, BaggingClassifier), (1, 3, RandomForest), (1, 1, ClusterBaggingClassifier), (1, 1, AdaBoostClassifier), (2, 2, GradientBoostClassifier)]
    # MODEL_LIST = MODEL_LIST

    MODEL_LIST = HIGGS_best_models

    depth_list = [model[0] for model in MODEL_LIST]
    n_estimators_list = [model[1] for model in MODEL_LIST]
    models = [model[2] for model in MODEL_LIST]

    run_times = []
    validation_scores = []
    
    single_dt_only = bool(set(MODEL_LIST) == set([SingleDT]))
    for depth, n_estimators, model_constructor in MODEL_LIST:
        print(f"___{model_constructor.__name__}___")

        print(f"Wl - max_depth: {depth:3}", end=",")
        print(f"n_estimators:{n_estimators:3}", end=",")

        if model_constructor.__name__ == "GradientBoostClassifier":
            weak_learner = lambda: DecisionTreeRegressor(max_depth=depth)
        else:
            weak_learner = lambda: DecisionTreeClassifier(max_depth=depth)

        start_time = timeit.default_timer()
        ############################################## Timed
        model = model_constructor(weak_learner, n_estimators)
        model.fit(X,y)

        ############################################## 
        run_times.append(timeit.default_timer() - start_time)
    
        validation_scores.append(model.score(validation_X, validation_y))
        

        print(f"Score: {model.score(validation_X, validation_y):5.3f}")
        print()


    data = {
    'models': [model.__name__ for model in models],
    'n_estimators': n_estimators_list,
    'depth': depth_list,
    'run_times': run_times,
    "validation_scores": validation_scores,
    }
        
    dataset.plot.plot_scatter(data)

    if (LOG_EXPERIMENT):
        plt.savefig(f"{LOGPATH}.png", bbox_inches='tight')
        with open(f'{LOGPATH}.json', 'w') as json_file:
            json.dump(data, json_file, indent=4)
    else:
        plt.show()
