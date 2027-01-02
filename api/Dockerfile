# A lancer depuis la racine du depot, avec model_B.pt present :
#   docker build -f api/Dockerfile -t agri-vision .
#   docker run --rm -p 8000:8000 agri-vision
FROM python:3.11-slim
WORKDIR /app
COPY api/requirements.txt api/requirements.txt
RUN pip install --no-cache-dir -r api/requirements.txt
COPY api/main.py api/demo.html api/
COPY model_B.pt .
RUN useradd --create-home appuser
USER appuser
EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
