import argparse
import pandas as pd


def load_data(path):
    df = pd.read_csv(path)
    return df


def create_target(df):
    # 1 if readmitted within 30 days, otherwise 0
    df["target"] = (df["readmitted"] == "<30").astype(int)    # Blank: which value means 30 days?
    return df


def show_balance(df):
    print(df["target"].value_counts())
    print(df["target"].value_counts(normalize=True))           # Blank: True or False? (gives percentages)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str)
    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = parse_args()
    df = load_data(args.data)
    df = create_target(df)
    show_balance(df)