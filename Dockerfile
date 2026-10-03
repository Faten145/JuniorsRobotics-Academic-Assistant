# syntax=docker/dockerfile:1

# Image de base légère avec Python déjà installé
FROM python:3.11-slim

# Dossier de travail à l'intérieur du conteneur
WORKDIR /app

# On copie d'abord SEULEMENT requirements.txt (pas tout le code) pour
# profiter du cache Docker : si le code change mais pas les dépendances,
# Docker ne réinstalle pas tout à chaque build -> builds bien plus rapides
COPY requirements.txt .

# --mount=type=cache garde les fichiers déjà téléchargés par pip d'une
# tentative de build à l'autre, MÊME EN CAS D'ÉCHEC — indispensable vu
# les coupures réseau fréquentes : un paquet déjà récupéré n'est plus
# jamais re-téléchargé, seuls ceux qui manquent encore le sont.
# On installe d'abord les paquets légers, puis chromadb (le plus lourd,
# à cause d'onnxruntime/kubernetes/grpc) séparément : si ça coupe sur
# chromadb, les paquets déjà installés avant restent acquis (couche
# Docker distincte), pas besoin de tout refaire.
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --default-timeout=300 --retries=15 \
    fastapi==0.141.1 "uvicorn[standard]==0.53.0" mlflow==3.15.1 scikit-learn==1.9.1 google-genai==2.23.0

RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --default-timeout=300 --retries=15 chromadb==1.5.9

# Maintenant on copie le reste du code et des données nécessaires
COPY api.py .
COPY rag.py .
COPY chroma_db ./chroma_db
COPY model_export ./model_export

# Port sur lequel l'API écoute à l'intérieur du conteneur
EXPOSE 8000

# Commande lancée au démarrage du conteneur
# (pas de --reload ici : --reload est un outil de développement,
# jamais utilisé en production/conteneur)
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]