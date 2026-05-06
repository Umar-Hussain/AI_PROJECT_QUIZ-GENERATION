import pandas as pd
import os


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def load_data():
    train = pd.read_csv(os.path.join(BASE_DIR, 'data', 'raw', 'train.csv'))
    val   = pd.read_csv(os.path.join(BASE_DIR, 'data', 'raw', 'dev.csv'))
    test  = pd.read_csv(os.path.join(BASE_DIR, 'data', 'raw', 'test.csv'))

    print("Train shape:", train.shape)
    print("Val shape:  ", val.shape)
    print("Test shape: ", test.shape)
    print("Columns:", list(train.columns))
    print("Answer balance:\n", train['answer'].value_counts())

    return train, val, test