import pandas as pd
import os
print(os.getcwd())

df = pd.read_csv(r"..\data\training.1600000.processed.noemoticon.csv", encoding="latin-1", header=None)
df.columns = ["target", "id", "date", "flag", "user", "text"]

df = df[["target", "text"]]  # Keep only needed columns
df["target"] = df["target"].replace(4, 1)

print(df.head())
print(df["target"].value_counts())
