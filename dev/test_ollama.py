import requests
import time

start = time.time()

response = requests.post(
    "http://localhost:11434/api/generate",
    json={
        "model": "llama3.2:3b",
        "prompt": "What is an image tag in HTML?",
        "stream": False
    }
)

end = time.time()

print("Time Taken:", round(end - start, 2), "seconds")
print()
print(response.json()["response"])