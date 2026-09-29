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
from fastapi import FastAPI
from pydantic import BaseModel
import mlflow

from google import genai
from rag import repondre_a_la_question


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

# Utilise la même base sqlite que train_classificateur.py, sinon l'API
# ne "verrait" pas les modèles enregistrés lors de l'entraînement.
mlflow.set_tracking_uri("sqlite:///mlflow.db")

# Charge la version 1 du classificateur depuis le Model Registry MLflow.
# Si tu as relancé train_classificateur.py plusieurs fois, adapte le
# numéro de version (visible dans 'mlflow ui' -> onglet Models).
modele_classificateur = mlflow.pyfunc.load_model(
    "models:/classificateur_intention_acarobotics/1"
)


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
    question = donnee.question

    # Classification de l'intention
    categorie = modele_classificateur.predict([question])[0]

    # Routage selon la catégorie
    if categorie == "question_cours":
        reponse, sources = repondre_a_la_question(question, client_gemini)
        return {
            "categorie": categorie,
            "reponse": reponse,
            "sources": list(set(sources)),
        }
    else:
        reponse = REPONSES_SIMPLES.get(categorie, "Je ne comprends pas cette question.")
        return {
            "categorie": categorie,
            "reponse": reponse,
            "sources": [],
        }


@app.get("/")
def accueil():
    return {"message": "API assistant pédagogique AcaROBOTICS — voir /docs pour tester"}
