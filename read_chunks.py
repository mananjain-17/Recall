import requests
import os

def create_embedding(text):   
    response = requests.post(
        "http://localhost:11434/api/embeddings",
        json={
            "model": "bge-m3",
            "prompt": text
        }
    )

    embedding = response.json()["embedding"]
    return embedding[:10]


files = os.listdir("jsons")
for file in files:
    json.load(file)



#print(create_embedding("my name is manan"))