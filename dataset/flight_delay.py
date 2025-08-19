import pandas as pd
import numpy as np
import os

import utils

def flight_delay(class_column="ArrDelay", delay_threshold=45  ,path="data\Flight_delay.csv"):
    """
    NOTE: if DepDelay is included score ~ 88 on single DT(max_depth=1)
    """
    assert os.path.exists(path)


    column_names = pd.read_csv(path, nrows=0).columns
    ALL_ZERO_COL = ["Cancelled", "CancellationCode", "Diverted"]
    NON_NUMBER_COL = ["Date", "UniqueCarrier", "Airline", "TailNum", "Origin", "Org_Airport", "Dest", "Dest_Airport"]
    DIRECT_DELAY_DATA = ["DepDelay", "CarrierDelay","WeatherDelay","NASDelay","SecurityDelay", "LateAircraftDelay"]
    COL_TO_IGNORE = [*ALL_ZERO_COL, *NON_NUMBER_COL, *DIRECT_DELAY_DATA]
    
    cols = [col for col in column_names if col not in COL_TO_IGNORE]
    
    df = pd.read_csv(path, usecols=cols)
    X, y = df.drop(columns=[class_column]), df[class_column].to_frame()
    cols = X.columns
    y['class'] = np.where(df['ArrDelay'] <= delay_threshold, -1, 1)
    y = y["class"].to_frame()


    X, y = utils.df_input_to_numpy(X, y)
    return X, y#, cols