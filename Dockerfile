# Image de base légère avec Python déjà installé
FROM python:3.11-slim

# Dossier de travail à l'intérieur du conteneur
WORKDIR /app

# On copie d'abord SEULEMENT requirements.txt (pas tout le code) pour
# profiter du cache Docker : si le code change mais pas les dépendances,
# Docker ne réinstalle pas tout à chaque build -> builds bien plus rapides
COPY requirements.txt .

RUN pip install --no-cache-dir --default-timeout=300 --retries=15 -r requirements.txt

# Maintenant on copie le reste du code et des données nécessaires
COPY api.py .
COPY rag.py .
COPY chroma_db ./chroma_db
COPY mlruns ./mlruns
COPY mlflow.db .

# Indique à MLflow d'utiliser la base sqlite copiée ci-dessus
# (cohérent avec mlflow.set_tracking_uri("sqlite:///mlflow.db") dans api.py)
ENV MLFLOW_TRACKING_URI=sqlite:///mlflow.db

# Port sur lequel l'API écoute à l'intérieur du conteneur
EXPOSE 8000

# Commande lancée au démarrage du conteneur
# (pas de --reload ici : --reload est un outil de développement,
# jamais utilisé en production/conteneur)
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
