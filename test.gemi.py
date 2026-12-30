from google import genai
from google.genai import errors
from config import get_gemini_api_key

client = genai.Client(api_key=get_gemini_api_key())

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
        break
    except Exception as e:
        print(f"FAILED ({type(e).__name__})")