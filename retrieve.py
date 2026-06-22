import pandas as pd
import numpy as np
import requests
from sklearn.metrics.pairwise import cosine_similarity

def create_embedding(text):   
    response = requests.post(
        "http://localhost:11434/api/embed",
        json={
            "model": "bge-m3",
            "input": text
        }
    )
    embedding = response.json()["embeddings"][0]
    return embedding


df = pd.read_pickle("embeddings.pkl")

# print(df.head)
# print()
# print(df.columns)

query = input("Ask ME: ")

# query_embedding = create_embedding(query)

# print(len(query_embedding))

# print(type(df.iloc[0]["embedding"]))
# print(len(df.iloc[0]["embedding"]))

query_embedding = create_embedding(query)

all_embeddings = df["embedding"].tolist()

# print(type(all_embeddings))
# print("Number of embeddings:", len(all_embeddings))
# print("Dimensions per embedding:", len(all_embeddings[0]))

scores = cosine_similarity(
    [query_embedding],
    all_embeddings
)[0]

#print(np.array(all_embeddings).shape)
print("Total scores:", len(scores))
print("Highest Score:", scores.max())
#print(scores[:10])

top_indices = scores.argsort()[-2:][::-1]
print(top_indices)

# for idx in top_indices:
#     print("\n" + "="*80)

#     print("Score:", scores[idx])
#     print("Title:", df.iloc[idx]["title"])
#     print("Chunk ID:", df.iloc[idx]["chunk_id"])

#     print("\nText:")
#     print(df.iloc[idx]["text"][:300])

#     row = df.iloc[idx]

#     print(row["title"])
#     print(row["start"])
#     print(row["end"])

# print(df.iloc[5221]["text"])
# print(df.iloc[5222]["text"])
# print(df.iloc[5223]["text"])

best_idx = top_indices[0]

for i in range(best_idx - 2, best_idx + 3):
    print("\n" + "="*80)
    print("Chunk ID:", df.iloc[i]["chunk_id"])
    print(df.iloc[i]["text"])

