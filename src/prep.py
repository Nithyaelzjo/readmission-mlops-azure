import argparse
import pandas as pd


def load_data(path):
    df = pd.read_csv(path, keep_default_na=False, na_values=["?"], low_memory=False)
    return df


def clean_data(df):
    # 1. Drop columns that are mostly empty or not useful
    df = df.drop(columns=["weight", "payer_code"])                # Blanks 1 & 2

    # 2. Fill the remaining missing values with "Unknown"
    cols_to_fill = ["medical_specialty", "race", "diag_1", "diag_2", "diag_3"]
    df[cols_to_fill] = df[cols_to_fill].fillna("Unknown")    # Blank 3
    return df
def encode_age(df):
    # "[70-80)" → "7" → 7
    df["age_group"] = df["age"].str[1].astype(int)     # Blank 1: position of the digit
    df = df.drop(columns=["age"])                         # Blank 2: whole-number type
    return df

def encode_binary(df):
    df["diabetesMed"] = (df["diabetesMed"] == "Yes").astype(int)
    df["change"] = (df["change"] == "Ch").astype(int)           # Blank 2: changed value, Blank 3: type
    return df

def create_target(df):
    df["target"] = (df["readmitted"] == "<30").astype(int)
    df = df.drop(columns=["readmitted"])
    return df


def save_data(df, path):
    df.to_csv(path, index=False)                           # Blank 4
    print(f"Saved {df.shape[0]} rows and {df.shape[1]} columns to {path}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str)
    parser.add_argument("--output", type=str)               # Blank 5
    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = parse_args()
    df = load_data(args.data)
    df = clean_data(df)
    df = encode_age(df)
    df = encode_binary(df)
    df = create_target(df)
    print(f"Missing values left: {df.isna().sum().sum()}")
    save_data(df, args.output)