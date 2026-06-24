import pandas as pd
import numpy as np
import requests
from sklearn.metrics.pairwise import cosine_similarity
from answer import generate_answer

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


df = pd.read_pickle("embeddings_overlap.pkl")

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

top_indices = scores.argsort()[-5:][::-1]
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

# best_idx = top_indices[0]
# print("\nBest Score:", scores[best_idx])
# SIMILARITY_THRESHOLD = 0.45

# if scores[best_idx] < SIMILARITY_THRESHOLD:
#     print("\n" + "=" * 80)
#     print("ANSWER")
#     print("=" * 80)
#     print("I could not find that information in the course material.")

#     print("\n" + "=" * 80)
#     print("SOURCE")
#     print("=" * 80)
#     print("No relevant course segment found.")

#     exit()

# start_idx = max(0, best_idx - 2)
# end_idx = min(len(df), best_idx + 3)

# context_parts = []

# for i in range(start_idx, end_idx):
#     row = df.iloc[i]    

#     context_parts.append(row["text"])



#     # print("Chunk ID:", row["chunk_id"])
#     # print("Title:", row["title"])
#     # print("Time:", row["start"], "-", row["end"])
#     # print()
#     # print(row["text"])
# title = df.iloc[best_idx]["title"]
# context = "\n\n".join(context_parts)
# start_time = df.iloc[start_idx]["start"]
# end_time = df.iloc[end_idx - 1]["end"]

# print(context)

best_idx = top_indices[0]
best_row = df.iloc[best_idx]

# Identify the video of the best matching chunk
video_number = best_row["number"]
title = best_row["title"]

start_idx = max(0, best_idx - 2)
end_idx = min(len(df), best_idx + 3)

context_parts = []
valid_rows = []

for i in range(start_idx, end_idx):
    row = df.iloc[i]

    # Do not include chunks from the next/previous video
    if row["number"] == video_number:
        context_parts.append(row["text"])
        valid_rows.append(row)

context = "\n\n".join(context_parts)

# Source metadata must come only from valid rows
start_time = valid_rows[0]["start"]
end_time = valid_rows[-1]["end"]
assert end_time >= start_time, "Timestamp error: context crossed a video boundary."

answer = generate_answer(
    query,
    context,
    title,
    start_time,
    end_time
)

print("\n" + "=" * 80)
print("ANSWER")
print("=" * 80)

print(answer)

answer_lower = answer.lower()

is_not_found = (
    "could not find" in answer_lower
    or "not enough information" in answer_lower
    or "not covered" in answer_lower
    or "not in the provided course material" in answer_lower
    or "couldn't find" in answer_lower
)

if not is_not_found:
    print("\n" + "=" * 80)
    print("SOURCE")
    print("=" * 80)
    print("Video:", title)
    print(f"Timestamp: {start_time:.2f} - {end_time:.2f}")
else:
    print("\nNo relevant source segment found.")
