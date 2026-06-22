import pandas as pd

df = pd.read_pickle("embeddings.pkl")

print(df.columns)
print()
print(df.head())
print()
print(df.shape)

