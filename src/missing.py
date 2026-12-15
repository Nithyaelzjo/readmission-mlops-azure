import argparse
import pandas as pd


def load_data(path):
    df = pd.read_csv(path, keep_default_na=False, na_values=["?"], low_memory=False)
    return df


def clean_data(df):
    # 1. Drop columns that are mostly empty or not useful
    df = df.drop(columns=["___", "___"])                 # Blanks 1 & 2: which two columns?

    # 2. Fill the remaining missing values with "Unknown"
    cols_to_fill = ["medical_specialty", "race", "diag_1", "diag_2", "diag_3"]
    df[cols_to_fill] = df[cols_to_fill].fillna("___")    # Blank 3: the fill value
    return df


def create_target(df):
    df["target"] = (df["readmitted"] == "<30").astype(int)
    df = df.drop(columns=["readmitted"])                 # remove the original column
    return df


def save_data(df, path):
    df.to_csv(path, index=___)                           # Blank 4: True or False? (don't save the row numbers)
    print(f"Saved {df.shape[0]} rows and {df.shape[1]} columns to {path}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str)
    parser.add_argument("--___", type=str)               # Blank 5: argument for where to save
    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = parse_args()
    df = load_data(args.data)
    df = clean_data(df)
    df = create_target(df)

    # Quick check: should print 0
    print(f"Missing values left: {df.isna().sum().sum()}")

    save_data(df, args.output)