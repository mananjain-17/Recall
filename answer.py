

import requests
import json

def generate_answer(question, context, title, start_time, end_time):

    prompt = f"""
You are an AI Teaching Assistant.

Answer the student's question using ONLY the provided course material.

Question:
{question}

Course Material:
{context}

Video Title:
{title}

Timestamp:
{start_time:.2f} - {end_time:.2f}

Rules:
- Answer using the course material only.
- Keep the answer concise.
- Do not invent technical details that are not supported by the material.
- If the retrieved material is clearly unrelated to the question, say:
  I could not find that information in the course material.


Answer:
"""

    response = requests.post(
    "http://localhost:11434/api/generate",
        json={
        "model": "llama3.2:3b",
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.1
            }
        }
    )

    return response.json()["response"]


def generate_answer_stream(question, context, title, start_time, end_time):

    prompt = f"""
You are an AI Teaching Assistant.

Answer the student's question using ONLY the provided course material.

Question:
{question}

Course Material:
{context}

Video Title:
{title}

Timestamp:
{start_time:.2f} - {end_time:.2f}

Rules:
- Answer using the course material only.
- Keep the answer concise.
- Do not invent technical details that are not supported by the material.
- If the retrieved material is clearly unrelated to the question, say:
  I could not find that information in the course material.


Answer:
"""

    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "llama3.2:3b",
            "prompt": prompt,
            "stream": True,
            "options": {
                "temperature": 0.1
            }
        },
        stream=True
    )

    for line in response.iter_lines():
        if line:
            decoded_line = line.decode('utf-8')
            json_line = json.loads(decoded_line)
            yield json_line.get("response", "")