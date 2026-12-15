FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
WORKDIR /app
# Toutes les dépendances d'exécution sont décrites dans requirements.txt :
# une seule liste à maintenir, identique pour l'utilisateur et pour l'image.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt \
    && useradd --create-home --uid 10001 service \
    && mkdir -p /app/artefacts
COPY src/ ./src/
COPY --chmod=0644 artefacts/modele.joblib ./artefacts/modele.joblib
USER 10001:10001
EXPOSE 8000
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
