import matplotlib.pyplot as plt
import numpy as np

def plot_2d_dataset(X,y, ax=None, fig=None):
    if ax is None:
        fig, ax = plt.subplots()
    
    ax.set_title("Dataset")
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap=plt.cm.Paired)

    return fig, ax

def plot_2d_boundaries(X,y, learner, step_size=0.02, ax=None, fig=None):
    if ax is None:
        fig, ax = plt.subplots()

    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, step_size),
                     np.arange(y_min, y_max, step_size))

    Z = learner.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    ax.contourf(xx, yy, Z, cmap=plt.cm.Paired)

    ax.scatter(X[:, 0], X[:, 1], c=y, s=20, cmap=plt.cm.Paired, edgecolor='k')
    
    if learner.__class__.__name__ == "ClusterBaggingClassifier":
        centroids = learner.clustering[-1].cluster_centers_
        ax.scatter(centroids[:, 0], centroids[:, 1], color="red", marker="x", s=20, cmap=plt.cm.Paired, edgecolor='k')
        
    ax.set_title(f'{learner.__class__.__name__}', fontsize=10)
    # plt.show()
    return fig, ax


def plot_scores(models, n_estimators, scores, plot_only_single=False, labels=None):
    # Generating a color palette
    colors = plt.cm.viridis(np.linspace(0, 1, len(scores)))
    colors = plt.cm.tab10(np.linspace(0, 1, len(scores)))  # Using 'tab10' colormap

    model_names = {
        "SingleDT": "SingleDT",
        "BaggingClassifier": "Bagging",
        "RandomForest": "Random Forest",
        "ClusterBaggingClassifier": "ClusterClassify",
        "AdaBoostClassifier": "AdaBoost",
        "GradientBoostClassifier": "GradientBoost"
    }

    if labels is None:
        labels = [model_names[models[i][0].__class__.__name__] for i in range(len(models))]
    else:
        labels = [model_names[label] for label in labels]

    # Plotting
    for i, (score, color) in enumerate(zip(scores, colors)):
        if (plot_only_single):
            plt.plot(n_estimators[:len(score)], score, label=labels[i], color=color, marker='o', linestyle='-')
        else:
            if labels[i] == "SingleDT":
                plt.plot(1, score, label=labels[i], color=color, marker='o', linestyle='-')
            else:
                plt.plot(n_estimators[:len(score)], score, label=labels[i], color=color, marker='o', linestyle='-')

    plt.xscale('log', base=2)
    plt.xticks([1, *n_estimators], [1, *n_estimators])

    plt.legend(bbox_to_anchor=(1,0.7), loc='upper left')  # Adjust these values to change position
    plt.title('Model Performance Comparison')
    plt.ylabel('Accuracy')

    if plot_only_single:
        plt.xlabel('Max Depth')
    else:
        plt.xlabel('Number of Estimators')
    # plt.legend()
    # plt.tight_layout(rect=[0, 0, 0.75, 1])
    plt.subplots_adjust(left=0.2, right=0.7, top=0.9, bottom=0.2)  # Adjust the padding values as needed
    plt.grid(True)


def plot_scatter(plot_data):
    labels = plot_data["models"]
    scores = plot_data["validation_scores"]
    runtime = plot_data["run_times"]

    colors = plt.cm.viridis(np.linspace(0, 1, len(labels)))
    colors = plt.cm.tab10(np.linspace(0, 1, len(labels)))  # Using 'tab10' colormap

    # Plotting
    for i, (score, color) in enumerate(zip(scores, colors)):
        plt.plot(runtime[i], score, label=labels[i], color=color, marker='o', linestyle='-')


    # Set the labels and title
    plt.xlabel('Runtime (seconds)')
    plt.ylabel('Accuracy')
    plt.title('Model Performance Comparison: Accuracy vs Runtime')
    plt.legend(bbox_to_anchor=(1,0.7), loc='upper left')  # Adjust these values to change position
    plt.subplots_adjust(left=0.2, right=0.7, top=0.9, bottom=0.2)  # Adjust the padding values as needed
    plt.grid(True)