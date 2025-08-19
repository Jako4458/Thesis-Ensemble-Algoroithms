import numpy as np
import pandas as pd

from utils import df_input_to_numpy
        
def random_sample(X, y, frac=None, n_samples=1, disjoint=False):
    assert not (disjoint == False and frac is None)

    if isinstance(X, pd.DataFrame):
        X, y = df_input_to_numpy(X,y)

    
    if disjoint:
        indecies = list(range(len(X)))
        np.random.shuffle(indecies)
        for i in np.array_split(indecies, n_samples):
            yield X[i], y[i]
    
    if not disjoint:
        indecies = list(range(len(X)))
        max_index = round(len(indecies) * frac)
        for _ in range(n_samples):
            np.random.shuffle(indecies)
            i = indecies[:max_index]
            yield X[i], y[i]
    
        # df = pd.concat([X, y], axis=1)
        # df = df.sample(frac=1).reset_index(drop=True)
        # # df = df.sample(frac=1, random_state=1).reset_index(drop=True)

        # if n_samples:
        #     if disjoint:
        #         for split_df in np.array_split(df, n_samples):
        #             yield split_df.drop(columns=["class"]), split_df["class"]
                
        #     if not disjoint:
        #         for _ in range(n_samples):
        #             split_df = df.sample(frac=frac).reset_index(drop=True)
        #             yield split_df.drop(columns=["class"]), split_df["class"]


def split_training_data(X, y, fracs=[0.8,0.1,0.1]):
    assert sum(fracs) == 1.0
    """
    Input fracs as wanted to split i.e fracs = [train_size,val_size,test_size]
    Note sum(fracs) must be 1 
    Return: Splits the dataset into training, validation, and testing
    """
    # randomize order
    X, y = list(random_sample(X, y, frac=1))[0]
     

    if (isinstance(X, np.ndarray)):
        train_index = np.floor(len(X)*fracs[0]).astype(int) # get frac[0] index
        val_index = train_index + np.floor(len(X)*fracs[1]).astype(int) # get [frac[0]:frac[1]]

        return (X[:train_index], y[:train_index]), (X[train_index:val_index], y[train_index:val_index]), (X[val_index:], y[val_index:])







if __name__ == "__main__":
    import dataset.wine
    import dataset.generated

    X,y = dataset.wine.get_wine_dataset()
    X,y = dataset.generated.generate_gaussian()

    # print(X, y)

    samples = list(random_sample(X,y, n_samples=7, frac=0.2, disjoint=False))
    print(samples[:2])
    
    sample_x, sample_y = next(random_sample(X,y, n_samples=7, frac=0.2, disjoint=False))
    print(sample_x, sample_y)

