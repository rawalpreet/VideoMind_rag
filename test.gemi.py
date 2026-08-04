from google import genai
from google.genai import errors

API_KEY = "AQ.Ab8RN6I6PcwfipcYfRWgqnAbe08nZJmvEGZ2-RaM_2fqP9aTtA"

client = genai.Client(api_key=API_KEY)

models_to_try = [
    "gemini-flash-latest",
    "gemini-pro-latest",
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash",
    "gemini-2.0-flash",
]

for model in models_to_try:
    print(f"\nTesting: {model}")
    try:
        response = client.models.generate_content(
            model=model,
            contents="Reply with only the word: SUCCESS"
        )
        print("✅ WORKS")
        print(response.text)
        break
    except Exception as e:
        print("❌ FAILED")
        print(e)