import numpy as np

def get_boone_dataset(path=r"data\MiniBooNE_PID.txt", shuffle=True):
    """
    The submitted file is set up as follows. In the first line is the the number of signal events followed by the number of background events. The signal events come first, followed by the background events. Each line, after the first line has the 50 particle ID variables for one event.
    """

    data = None

    with open(path) as file:
        data = file.read().split("\n")

    data = [line.split() for line in data]
    data = [[float(num) for num in line] for line in data]
    y = [1]*int(data[0][0]) + [-1]*int(data[0][1])
    X = data[1:-1] # Cuts first label line and last empty line

    if shuffle:
        index = np.random.permutation(len(X))
        shuffle_X = [X[i] for i in index]
        shuffle_y = [y[i] for i in index]
        X,y = shuffle_X, shuffle_y

    return np.array(X), np.array(y)#, cols

if __name__ == "__main__":
    get_boone_dataset()