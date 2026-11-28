FROM python:3.11-slim
WORKDIR /app
# Campus embeddings run on CPU; avoid downloading CUDA runtime dependencies.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY . .
RUN pip install --no-cache-dir .
EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
