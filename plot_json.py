import json
import matplotlib.pyplot as plt

import dataset.plot


if __name__ == "__main__":
    FILES = [
        # "experiments/max_depth_3.json",
        # "experiments/max_depth_5.json",
        # "experiments/max_depth_7.json",
        # "experiments/max_depth_9.json",
        # "experiments/max_depth_11.json",
        "experiments/14-05_14-20-05.json",
    ]

    for FILE in FILES:
        data = None

        with open(FILE) as file:
            data = json.load(file)

        single_dt_only = bool(set(data["models"]) == set(["SingleDT"]))

        
        dataset.plot.plot_scores(data["models"], data["n_estimators"], data["validation_scores"], plot_only_single=single_dt_only, labels=data["models"])
        
        plt.savefig(f"{FILE[:-5]}_.png", bbox_inches='tight')
        plt.show()