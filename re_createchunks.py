# Version 2 Chunking Strategy

# Problem:
# Raw Whisper segments produced incomplete context.

# Solution:
# Merge neighboring segments using overlapping windows
# (Window Size = 10, Overlap = 3).

import json
import os

os.makedirs("new_jsons", exist_ok=True)

json_files = os.listdir("jsons")

for json_file in json_files:

    with open(f"jsons/{json_file}", "r") as f:
        content = json.load(f)

    segments = content["chunks"]

    chunks = []

    WINDOW_SIZE = 10
    OVERLAP = 3
    STEP = WINDOW_SIZE - OVERLAP

    for i in range(0, len(segments), STEP):

        window = segments[i:i+WINDOW_SIZE]

        if not window:
            continue

        start = window[0]["start"]
        end = window[-1]["end"]

        text = " ".join(
            segment["text"].strip()
            for segment in window
        )

        chunks.append({
            "number": window[0]["number"],
            "title": window[0]["title"],
            "start": start,
            "end": end,
            "text": text
        })

    chunks_with_metadata = {
        "chunks": chunks,
        "text": content["text"]
    }

    with open(f"new_jsons/{json_file}", "w") as f:
        json.dump(chunks_with_metadata, f)