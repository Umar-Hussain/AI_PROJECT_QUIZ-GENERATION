import pandas as pd
import os
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def load_data():
    df = pd.read_csv(os.path.join(BASE_DIR, 'data', 'raw', 'train.csv'))

    print("Full dataset shape:", df.shape)
    print("Columns:", list(df.columns))
    print("Answer balance:\n", df['answer'].value_counts())

    train, temp = train_test_split(df, test_size=0.20, random_state=42, stratify=df['answer'])
    val, test   = train_test_split(temp, test_size=0.50, random_state=42, stratify=temp['answer'])

    print(f"\nTrain : {len(train):,} rows")
    print(f"Val   : {len(val):,} rows")
    print(f"Test  : {len(test):,} rows")

    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)