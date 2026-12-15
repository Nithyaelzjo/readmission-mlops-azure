import argparse
import pandas as pd


def load_data(path):
    df = pd.read_csv(path)
    return df


def show_column(df, column):
    print(f"Unique values: {df[column].nunique()}")
    print("Top 5 values:")
    print(df[column].value_counts().head(5))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str)
    parser.add_argument("--column", type=str)
    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = parse_args()
    df = load_data(args.data)
    show_column(df, args.column)