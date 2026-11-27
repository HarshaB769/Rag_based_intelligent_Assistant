
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(override=True)

key = os.getenv("GROQ_API_KEY", "").strip()

if not key:
    raise ValueError("GROQ_API_KEY not found")

client = OpenAI(
    api_key=key,
    base_url="https://api.groq.com/openai/v1"
)

try:
    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {"role": "user", "content": "Say hello"}
        ],
        temperature=0.2
    )

    print("SUCCESS! Groq API is working.")
    print(response.choices[0].message.content)

except Exception as e:
    print("ERROR:", e)
