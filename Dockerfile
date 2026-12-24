FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY indusmind/ indusmind/
COPY artifacts/model.json artifacts/model.json
USER 10001
CMD ["python","-m","uvicorn","indusmind.api:app","--host","0.0.0.0","--port","8000"]
