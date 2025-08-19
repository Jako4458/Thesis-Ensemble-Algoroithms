import sys
import math
import builtins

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
    VERBOSE = True
    LOG_EXPERIMENT = True
    DATASET = "boone"

    if (LOG_EXPERIMENT):
        orig_stdout = sys.stdout
        LOGPATH = fr'experiments\{DATASET}_{datetime.strftime(datetime.now(), "%d-%m_%H-%M-%S")}'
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

    ###################################################################

    models = []
    validation_scores = []

    DEPTH = 3
    if (len(sys.argv) >= 3 and sys.argv[1] == "-depth"):
        DEPTH = int(sys.argv[2])

    MODEL_LIST = [SingleDT, BaggingClassifier, RandomForest, ClusterBaggingClassifier, AdaBoostClassifier, GradientBoostClassifier]
    # MODEL_LIST = [SingleDT]
    single_dt_only = bool(set(MODEL_LIST) == set([SingleDT]))
    for model_constructor in MODEL_LIST:
        print(f"___{model_constructor.__name__}___")
        models.append([])
        validation_scores.append([])
        n_estimators_list = []

        # for n in range(1,17): # with 2n+1 [3,..,33]
        for n in range(1,9): # 1,9 for experiments max at 8^2+1 = 257
            if single_dt_only:
                n_estimators = 1
                DEPTH = (2**n)+1
                DEPTH = (2*n)+1
            else:
                n_estimators = (2**n)+1

            if model_constructor.__name__ == "GradientBoostClassifier":
                weak_learner = lambda: DecisionTreeRegressor(max_depth=DEPTH)
            else:
                weak_learner = lambda: DecisionTreeClassifier(max_depth=DEPTH)


            if single_dt_only:
                n_estimators_list.append(DEPTH) 
            else:
                n_estimators_list.append(n_estimators)

            if (len(models[-1]) == 0):
                model = model_constructor(weak_learner, n_estimators)
            else:
                model = model_constructor(weak_learner, n_estimators, model=models[-1][-1])
            

            print(f"Wl - max_depth: {model.weak_learner().max_depth:3}", end=",")
            print(f"n_estimators:{model.n_estimators:3}", end=",")
            
            model.fit(X,y)

            models[-1].append(model)
            validation_scores[-1].append(model.score(validation_X, validation_y))

            print(f"Score: {model.score(validation_X, validation_y):5.3f}")
            # print(f"Exp loss: {model.exp_loss(validation_X, validation_y):5.3f}")

            if model_constructor.__name__ == "SingleDT":                
                if (not single_dt_only):
                    n_estimators_list[-1] = 1 
                    break



        
        # if model_constructor.__name__ != "SingleDT": print()
                
        print()

    best_models = [np.argmax(validation_scores[i]) for i in range(len(validation_scores))]
    # testing_score = [models[i][best_models[i]].score(testing_X,testing_y) for i in range(len(models))]
    # [print(f"{models[i][0].__class__.__name__}: best validation model - testing score {testing_score[i]}") for i in range(len(models))]

    ###################################################################
    # fig, ax = dataset.plot.plot_2d_boundaries(testing_X, testing_y, bagging, fig=fig, ax=ax)
    
    # fig, ax = plt.subplots()

    # ax[0].plot(ada_boost_exp_losses, 'b--', label='exp loss')
    # ax[0].plot(1.0 - np.array(ada_boost_scores), 'm--', label='0-1 Loss')
    # ax[0].legend(fontsize=15)
    # ax[0].set_title('Loss Per Iteration for AdaBoost', fontsize=10)
    
    # ? Plot weak learners boundaries for and lastly a complete models
    
    if (X[0].shape[0] == 2):
        fig, ax = plt.subplots(1, len(models[-1][-1].models)+1)
        for i in range(len(models[-1][-1].models)):
            dataset.plot.plot_2d_boundaries(original_X, original_y, models[-1][-1].models[i], fig=fig, ax=ax[i])
        
        dataset.plot.plot_2d_boundaries(original_X, original_y, models[-1][-1], fig=fig, ax=ax[-1])

    dataset.plot.plot_scores(models, n_estimators_list, validation_scores, plot_only_single=single_dt_only)
    data = {
    'models': [models[i][0].__class__.__name__ for i in range(len(models))],
    "validation_scores": validation_scores,
    'n_estimators': n_estimators_list
    }
    # plt.show()
    
    # if (X[0].shape[0] == 2):

    #     fig, ax = plt.subplots(math.ceil(len(models)/2), 2)
    #     for i in range(len(models)):
    #         dataset.plot.plot_2d_boundaries(original_X, original_y, models[i][best_models[i]], fig=fig, ax=ax[i//2][i%2])
        
    if (LOG_EXPERIMENT):
        plt.savefig(f"{LOGPATH}.png", bbox_inches='tight')
        with open(f'{LOGPATH}.json', 'w') as json_file:
            json.dump(data, json_file, indent=4)
    else:
        plt.show()

    # if (LOG_EXPERIMENT):
    #     LOGFILE.close()