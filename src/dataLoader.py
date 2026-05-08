import pandas as pd
import os
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_data():
    df = pd.read_csv(
        os.path.join(BASE_DIR, 'data', 'raw', 'train.csv'),
        index_col=0,
    )

    print("Full dataset shape (raw):", df.shape)

    # Drop rows with missing option text (~14 rows in RACE).
    before = len(df)
    df = df.dropna(subset=['A', 'B', 'C', 'D'])
    print(f"Dropped {before - len(df)} rows with null option text.")

    # Drop exact duplicate (id, question) pairs (~19 rows in RACE).
    before = len(df)
    df = df.drop_duplicates(subset=['id', 'question'])
    print(f"Dropped {before - len(df)} duplicate (id, question) rows.")

    print("Cleaned dataset shape:", df.shape)
    print("Columns:", list(df.columns))
    print("Answer balance:\n", df['answer'].value_counts())

    train, temp = train_test_split(
        df, test_size=0.20, random_state=42, stratify=df['answer']
    )
    val, test = train_test_split(
        temp, test_size=0.50, random_state=42, stratify=temp['answer']
    )

    print(f"\nTrain : {len(train):,} rows")
    print(f"Val   : {len(val):,} rows")
    print(f"Test  : {len(test):,} rows")

    return (
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test.reset_index(drop=True),
    )
