import os
from dotenv import load_dotenv
load_dotenv()

from langchain_google_genai import ChatGoogleGenerativeAI

MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
MAX_ROUNDS = 3            # hard cap on researcher -> critic loops
MAX_SUBQUESTIONS = 4
SEARCH_RESULTS = 4


from langchain_core.rate_limiters import InMemoryRateLimiter


def make_llm(api_key=None):
    # Free tier allows 15 requests/min; 0.2/sec = 12/min leaves headroom.
    limiter = InMemoryRateLimiter(requests_per_second=0.2,
                                  check_every_n_seconds=0.1,
                                  max_bucket_size=1)
    return ChatGoogleGenerativeAI(model=MODEL, max_retries=6,
                                  google_api_key=api_key, rate_limiter=limiter)