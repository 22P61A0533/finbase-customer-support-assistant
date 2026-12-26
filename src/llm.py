
import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai


PROJECT_ROOT = Path(__file__).resolve().parent.parent

load_dotenv(PROJECT_ROOT / ".env")


def create_gemini_client():

    # First, check the local environment variable.
    api_key = os.getenv("GEMINI_API_KEY")

    # If not available, check Streamlit Cloud Secrets.
    if not api_key:
        try:
            import streamlit as st
            api_key = st.secrets.get("GEMINI_API_KEY")
        except Exception:
            api_key = None

    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY not found. "
            "Configure it in .env or Streamlit Secrets."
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
