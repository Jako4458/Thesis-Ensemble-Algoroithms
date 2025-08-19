import pandas as pd
import numpy as np
import os

import utils

# def higgs(class_column="" , num_rows= 200_000 , path="data\HIGGS.csv.gz"):
def get_higgs_dataset(num_rows= 200_000, path="data\HIGGS.csv.gz"):
    """
    """

    df = pd.read_csv(path, compression='gzip', nrows=num_rows, header=None)
    
    X = df.iloc[:, 1:21]
    y = df.iloc[:, 0].replace({1.0: 1, 0.0: -1}).to_frame()
    column_names = df.columns
    
    X, y = utils.df_input_to_numpy(X, y)
    return X, y#, cols