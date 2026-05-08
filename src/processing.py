import re
import os
import sys
import pandas as pd

# Make dataLoader importable regardless of CWD.
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from dataLoader import load_data, BASE_DIR

ARTICLE_TRUNC = 500  # chars kept from article when building `combined`


def clean(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^\w\s]', ' ', text)  # remove punctuation
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def expand_options(df):
    article_clean  = df['article'].apply(clean).reset_index(drop=True)
    question_clean = df['question'].apply(clean).reset_index(drop=True)
    answer_series  = df['answer'].reset_index(drop=True)

    dfs = []
    for option in ['A', 'B', 'C', 'D']:
        option_clean = df[option].apply(clean).reset_index(drop=True)
        temp = pd.DataFrame({
            'article':      article_clean,
            'question':     question_clean,
            'option_text':  option_clean,
            'option_label': option,
            'combined':     article_clean.str[:ARTICLE_TRUNC] + ' ' + question_clean + ' ' + option_clean,
            'label':        (answer_series == option).astype(int),
        })
        dfs.append(temp)

    return (
        pd.concat(dfs, ignore_index=True)
          .sample(frac=1, random_state=42)
          .reset_index(drop=True)
    )


if __name__ == '__main__':
    out_dir = os.path.join(BASE_DIR, 'data', 'processed')
    os.makedirs(out_dir, exist_ok=True)

    train, val, test = load_data()

    print("\nExpanding options...")
    train_exp = expand_options(train)
    val_exp   = expand_options(val)
    test_exp  = expand_options(test)

    print("\nLabel balance (should be ~0.25):", round(train_exp['label'].mean(), 4))
    print("Train shape:", train_exp.shape)
    print("Val   shape:", val_exp.shape)
    print("Test  shape:", test_exp.shape)

    train_exp.to_csv(os.path.join(out_dir, 'train_expanded.csv'), index=False)
    val_exp.to_csv  (os.path.join(out_dir, 'val_expanded.csv'),   index=False)
    test_exp.to_csv (os.path.join(out_dir, 'test_expanded.csv'),  index=False)

    print(f"\nDone! Files saved to {out_dir}")
