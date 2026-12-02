FROM python:3.11-slim

# Hugging Face Spaces runs containers as user 1000
RUN useradd -m -u 1000 user
USER user

ENV PATH="/home/user/.local/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    DEEPEVAL_TELEMETRY_OPT_OUT=YES \
    LLMWATCH_LOCK_API_URL=1

WORKDIR /home/user/app

# Install dependencies first so Docker can cache this layer
COPY --chown=user requirements.txt .
RUN pip install --user -r requirements.txt

COPY --chown=user . .

EXPOSE 7860
CMD ["python", "start.py"]