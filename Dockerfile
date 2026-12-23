FROM python:3.12-slim

WORKDIR /app

# Install lightweight CPU PyTorch first so the image stays clean
COPY requirements.txt .
RUN pip install --no-cache-dir \
    fastapi[standard] redis numpy httpx pytest python-dotenv transformers \
    && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY app ./app
COPY tests ./tests

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]