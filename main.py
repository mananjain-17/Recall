import pandas as pd
import requests
from sklearn.metrics.pairwise import cosine_similarity

from answer import generate_answer


EMBEDDINGS_FILE = "embeddings_overlap.pkl"
EMBEDDING_MODEL = "bge-m3"
TOP_K = 5


def create_embedding(text):
    response = requests.post(
        "http://localhost:11434/api/embed",
        json={
            "model": EMBEDDING_MODEL,
            "input": text
        }
    )

    response.raise_for_status()
    return response.json()["embeddings"][0]


def format_timestamp(seconds):
    seconds = int(seconds)
    minutes = seconds // 60
    remaining_seconds = seconds % 60

    return f"{minutes:02d}:{remaining_seconds:02d}"


def answer_is_refusal(answer):
    answer_lower = answer.lower()

    refusal_phrases = [
        "could not find",
        "couldn't find",
        "not enough information",
        "not covered",
        "not in the provided course material",
        "no relevant source",
        "does not provide"
    ]

    return any(phrase in answer_lower for phrase in refusal_phrases)


def retrieve_context(query, df):
    query_embedding = create_embedding(query)

    all_embeddings = df["embedding"].tolist()

    scores = cosine_similarity(
        [query_embedding],
        all_embeddings
    )[0]

    top_indices = scores.argsort()[-TOP_K:][::-1]

    best_idx = top_indices[0]
    best_score = scores[best_idx]
    best_row = df.iloc[best_idx]

    # Identify the video of the best matching chunk.
    video_number = best_row["number"]
    title = best_row["title"]

    # Take nearby chunks for richer context.
    start_idx = max(0, best_idx - 2)
    end_idx = min(len(df), best_idx + 3)

    context_parts = []
    valid_rows = []

    for i in range(start_idx, end_idx):
        row = df.iloc[i]

        # Do not include chunks from a different video.
        if row["number"] == video_number:
            context_parts.append(row["text"])
            valid_rows.append(row)

    # Fallback: always retain the best chunk.
    if not valid_rows:
        context_parts = [best_row["text"]]
        valid_rows = [best_row]

    context = "\n\n".join(context_parts)

    # Metadata comes only from chunks included in context.
    start_time = min(row["start"] for row in valid_rows)
    end_time = max(row["end"] for row in valid_rows)

    return context, title, start_time, end_time, best_score


def main():
    print("\nAI Teaching Assistant")
    print("Ask questions based on the Web Development course.")
    print("Type 'exit' to close the assistant.\n")

    df = pd.read_pickle(EMBEDDINGS_FILE)

    while True:
        query = input("How can I help you Today!:\n->").strip()

        if query.lower() in {"exit", "quit"}:
            print("\nGoodbye.")
            break

        if not query:
            print("Please enter a question.\n")
            continue

        context, title, start_time, end_time, score = retrieve_context(query, df)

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
        print(answer.strip())

        # Only show source metadata if the model actually found support.
        if not answer_is_refusal(answer):
            print("\n" + "=" * 80)
            print("SOURCE")
            print("=" * 80)
            print(f"Video: {title}")
            print(
                f"Timestamp: "
                f"{format_timestamp(start_time)} - {format_timestamp(end_time)}"
            )
            #print retrieval score
            #print(f"Retrieval score: {score:.4f}")

        else:
            print("\nNo relevant source segment found.")

        print()


if __name__ == "__main__":
    main()