"""
API de l'assistant pédagogique AcaROBOTICS.

Reçoit une question, la classe par intention (classificateur MLflow),
puis route vers le RAG (si "question_cours") ou vers une réponse simple
pour les autres catégories.

Installation :
    pip install fastapi uvicorn mlflow

Variable d'environnement requise (comme pour rag.py) :
    $env:GOOGLE_API_KEY = "ta-clé-ici"

Pour lancer :
    uvicorn api:app --reload

Puis ouvre http://127.0.0.1:8000/docs pour tester la route /ask.
"""

import os
import time
import logging
from logging.handlers import RotatingFileHandler
from collections import defaultdict
from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel
import mlflow

from google import genai
from rag import repondre_a_la_question

# Charge les variables définies dans le fichier .env (ex: GOOGLE_API_KEY)
# dans l'environnement, comme si tu les avais tapées avec $env:... toi-même
load_dotenv()


# Configuration du logging : écrit dans la console ET dans un fichier.
# RotatingFileHandler limite la taille du fichier (5 Mo max, 3 fichiers
# de sauvegarde) pour qu'il ne grossisse pas indéfiniment en production.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(),
        RotatingFileHandler("api.log", maxBytes=5_000_000, backupCount=3),
    ],
)
logger = logging.getLogger("assistant_acarobotics")


# Compteurs en mémoire pour le mini tableau de bord /stats.
# Simple et suffisant pour un prototype : remis à zéro si l'API
# redémarre (contrairement à une vraie base de métriques comme
# Prometheus, hors périmètre pour ce stage mais mentionné comme piste
# d'amélioration).
stats = {
    "nb_requetes_total": 0,
    "nb_par_categorie": defaultdict(int),
    "nb_erreurs": 0,
    "somme_duree_ms": 0,
}


app = FastAPI(title="Assistant pédagogique AcaROBOTICS")


# --- Chargement des ressources UNE SEULE FOIS au démarrage de l'API ---
# (pas à chaque requête, ce serait beaucoup trop lent)

cle_api = os.environ.get("GOOGLE_API_KEY")
if not cle_api:
    raise RuntimeError(
        "GOOGLE_API_KEY n'est pas définie. "
        "Lance d'abord (PowerShell) : $env:GOOGLE_API_KEY = \"ta-clé-ici\""
    )

client_gemini = genai.Client(api_key=cle_api)

# Charge le modèle depuis le dossier exporté par train_classificateur.py
# (mlflow.sklearn.save_model) — un simple dossier autonome, sans
# dépendance à mlruns/mlflow.db/Model Registry. Ça évite le problème des
# chemins absolus Windows enregistrés par MLflow, qui cassent une fois
# copiés dans un conteneur Linux.
modele_classificateur = mlflow.sklearn.load_model("model_export")


# --- Schéma de la requête entrante ---

class QuestionInput(BaseModel):
    question: str


# --- Réponses simples pour les catégories qui ne passent pas par le RAG ---

REPONSES_SIMPLES = {
    "demande_exercice": "Cette fonctionnalité (génération d'exercices) arrive bientôt !",
    "probleme_technique": "Pour ce type de problème technique, contacte un formateur du centre.",
    "autre": "Cette question sort de mon domaine (cours de robotique/IA) — contacte l'administration du centre.",
}


# --- Route principale ---

@app.post("/ask")
def poser_question(donnee: QuestionInput):
    """
    Reçoit une question, détermine son intention, puis :
    - si "question_cours" -> appelle le RAG pour une réponse détaillée
    - sinon -> renvoie une réponse simple prédéfinie selon la catégorie
    """
    debut = time.time()
    question = donnee.question

    try:
        # Classification de l'intention
        categorie = modele_classificateur.predict([question])[0]

        # Routage selon la catégorie
        if categorie == "question_cours":
            reponse, sources = repondre_a_la_question(question, client_gemini)
            resultat = {
                "categorie": categorie,
                "reponse": reponse,
                "sources": list(set(sources)),
            }
        else:
            reponse = REPONSES_SIMPLES.get(categorie, "Je ne comprends pas cette question.")
            resultat = {"categorie": categorie, "reponse": reponse, "sources": []}

        duree_ms = round((time.time() - debut) * 1000)
        logger.info(f"question='{question}' | categorie={categorie} | duree_ms={duree_ms}")

        stats["nb_requetes_total"] += 1
        stats["nb_par_categorie"][categorie] += 1
        stats["somme_duree_ms"] += duree_ms

        return resultat

    except Exception as erreur:
        duree_ms = round((time.time() - debut) * 1000)
        logger.error(f"question='{question}' | ERREUR: {erreur} | duree_ms={duree_ms}")
        stats["nb_requetes_total"] += 1
        stats["nb_erreurs"] += 1
        raise


@app.get("/stats")
def obtenir_statistiques():
    """
    Mini tableau de bord : donne un aperçu de l'usage de l'API depuis
    son démarrage (nombre de requêtes, répartition par catégorie,
    temps de réponse moyen, taux d'erreur).
    """
    total = stats["nb_requetes_total"]
    duree_moyenne_ms = round(stats["somme_duree_ms"] / total) if total > 0 else 0

    return {
        "nb_requetes_total": total,
        "nb_par_categorie": dict(stats["nb_par_categorie"]),
        "nb_erreurs": stats["nb_erreurs"],
        "duree_moyenne_ms": duree_moyenne_ms,
    }


@app.get("/")
def accueil():
    return {"message": "API assistant pédagogique AcaROBOTICS — voir /docs pour tester"}
