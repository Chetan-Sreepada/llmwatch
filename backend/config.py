import os
from dotenv import load_dotenv

# Reads the .env file in D:\llmwatch and loads it into environment variables
load_dotenv()

# Stop DeepEval from sending anonymous usage data
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
DEFAULT_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
REQUEST_TIMEOUT = float(os.getenv("GROQ_TIMEOUT", "30"))

# The model that grades answers (DeepEval "judge")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "openai/gpt-oss-20b")

# Langfuse (the SDK itself reads these same variables from the environment)
LANGFUSE_PUBLIC_KEY = os.getenv("LANGFUSE_PUBLIC_KEY")
LANGFUSE_SECRET_KEY = os.getenv("LANGFUSE_SECRET_KEY")
LANGFUSE_BASE_URL = os.getenv("LANGFUSE_BASE_URL", "https://cloud.langfuse.com")
LANGFUSE_ENABLED = bool(LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY)