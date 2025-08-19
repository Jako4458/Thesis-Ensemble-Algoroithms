import pandas as pd
import numpy as np

def df_input_to_numpy(X, y):
    if isinstance(X, pd.DataFrame):
        X = X.to_numpy()
    if isinstance(y, pd.DataFrame):
        y = np.array([i[0] for i in y.to_numpy()])

    return X, y