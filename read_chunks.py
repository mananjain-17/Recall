import requests
import os
import json
import pandas as pd

def create_embedding(text_list):   
    response = requests.post(
        "http://localhost:11434/api/embed",
        json={
            "model": "bge-m3",
            "input": text_list
        }
    )
    data = response.json()

    print("\n---------------")
    print(data)
    print("----------------\n")

    return data.get("embeddings", [])
    

jsons = os.listdir("new_jsons")

my_dicts = []
chunk_id = 0

for json_file in jsons:

    with open(f"new_jsons/{json_file}") as f:
        content = json.load(f)

    print(f"\nProcessing {json_file}")

    texts = [c["text"] for c in content["chunks"]]

    embeddings = []

    BATCH_SIZE = 100

    for i in range(0, len(texts), BATCH_SIZE):

        batch = texts[i:i+BATCH_SIZE]

        print(
            f"Batch {i//BATCH_SIZE + 1} "
            f"({i} to {min(i+BATCH_SIZE, len(texts))})"
        )

        batch_embeddings = create_embedding(batch)

        embeddings.extend(batch_embeddings)

    print(f"Chunks: {len(texts)}")
    print(f"Embeddings: {len(embeddings)}")

    assert len(texts) == len(embeddings)

    for i, chunk in enumerate(content["chunks"]):

        chunk["chunk_id"] = chunk_id
        chunk["embedding"] = embeddings[i]

        chunk_id += 1

        my_dicts.append(chunk)



df = pd.DataFrame.from_records(my_dicts)

print("Total Chunks:", len(df))

df.to_pickle("embeddings_overlap.pkl")

print(df.shape)
print(df.columns)
