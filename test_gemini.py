import os
import requests
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
model = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")

print(f"Key loaded: {bool(api_key)}")
print(f"Model: {model}")

url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
payload = {
    "systemInstruction": {"parts": [{"text": "You are a helpful assistant."}]},
    "contents": [{"role": "user", "parts": [{"text": "Hello"}]}],
    "generationConfig": {
        "temperature": 0.1,
        "maxOutputTokens": 100
    }
}

try:
    response = requests.post(url, json=payload)
    print(f"Status: {response.status_code}")
    response.raise_for_status()
    print("Success:")
    print(response.json())
except requests.exceptions.HTTPError as e:
    print(f"HTTPError: {e}")
    print(f"Response Body: {e.response.text}")
except Exception as e:
    print(f"Other Error: {e}")
