import pandas as pd

df = pd.read_pickle("embeddings_overlap.pkl")

print(df.columns)
print()
print(df.head())
print()
print(df.shape)
print(df.iloc[0]["text"])

