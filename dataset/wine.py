import pandas as pd
from ucimlrepo import fetch_ucirepo 

from utils import df_input_to_numpy

def get_wine_dataset(as_numpy=True):
    """
    https://archive.ics.uci.edu/dataset/109/wine
    """
    #! NOTE include_classes is hardcoded to [1,2] with replacement
    INCLUDE_CLASSES=[1,2]

    # fetch dataset 
    wine = fetch_ucirepo(id=109) 
    
    # data (as pandas dataframes) 
    X = wine.data.features 
    y = wine.data.targets 
    # y = list(y["class"])
    
    # # metadata 
    # print(wine.metadata) 
    # print(wine.variables) 
    
    # df with included classes
    df_rows_to_keep = []
    classes_to_keep = []

    if INCLUDE_CLASSES is not None:
        for i in INCLUDE_CLASSES:
            start_row, end_row = list(y["class"]).index(i), list(y["class"]).index(i+1)
            df_rows_to_keep.append(X.iloc[start_row:end_row])
            classes_to_keep.append(y.iloc[start_row:end_row])

    X = pd.concat(df_rows_to_keep)
    y = pd.concat(classes_to_keep)
    y.replace(2, -1, inplace=True)
    col_list = X.columns.tolist()

    if (as_numpy):
        X,y = df_input_to_numpy(X,y)

    return X, y#, col_list

if __name__ == "__main__":
    X,y = get_wine_dataset()
    y_count = {i: len([n for n in y if n == i]) for i in set(y)}
    print(X[:1])
    print(set(y))