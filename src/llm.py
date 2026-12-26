
import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai

# Find the project root folder
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load environment variables from .env
load_dotenv(PROJECT_ROOT / ".env")

def create_gemini_client():
    """
    Create a Gemini client using the API key.
    """

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY not found. "
            "Please check your .env file."
        )

    client = genai.Client(api_key=api_key)

    return client

def test_gemini_connection():

    print("\nFINBASE GEMINI CONNECTION TEST")

    client = create_gemini_client()

    print("API key loaded successfully.")
    print("Sending test question to Gemini...")

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents="Reply with exactly: FinBase connection successful."
    )

    print("\nGemini response:")
    print(response.text)

    print("\nGemini connection test completed.")

if __name__ == "__main__":
    test_gemini_connection()