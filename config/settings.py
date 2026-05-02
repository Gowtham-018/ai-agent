# Configuration settings
import os
from dotenv import load_dotenv

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if GOOGLE_API_KEY == "your_google_api_key_here":
    GOOGLE_API_KEY = None
    print("WARNING: GOOGLE_API_KEY is using the placeholder value. Please set a valid key in .env.")
MODEL_NAME = os.getenv("MODEL_NAME", "gemini-1.5-flash")
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.7"))