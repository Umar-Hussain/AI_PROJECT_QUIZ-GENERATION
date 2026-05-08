import re
import pandas as pd
import os
from dataLoader import load_data

def clean(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def expand_options(df):
    dfs = []
    for option in ['A', 'B', 'C', 'D']:
        temp = pd.DataFrame({
            'article':      df['article'].apply(clean),
            'question':     df['question'].apply(clean),
            'option_text':  df[option].apply(clean),
            'option_label': option,
            'combined':     df['article'].apply(clean).str[:500] + ' ' +
                            df['question'].apply(clean) + ' ' +
                            df['question'].apply(clean) + ' ' +
                            df[option].apply(clean) + ' ' +
                            df[option].apply(clean),
            'label':        (df['answer'] == option).astype(int)
        })
        dfs.append(temp)
    return pd.concat(dfs, ignore_index=True)

if __name__ == '__main__':
    train, val, test = load_data()

    print("\nExpanding options...")
    train_exp = expand_options(train)
    val_exp   = expand_options(val)
    test_exp  = expand_options(test)

    print("Label balance (should be ~0.25):", train_exp['label'].mean())

    os.makedirs('data/processed', exist_ok=True)

    train_exp.to_csv('data/processed/train_expanded.csv', index=False)
    val_exp.to_csv('data/processed/val_expanded.csv',     index=False)
    test_exp.to_csv('data/processed/test_expanded.csv',   index=False)

    print("Done! Files saved to data/processed/")