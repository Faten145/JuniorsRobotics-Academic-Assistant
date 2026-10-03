"""
RAG complet pour l'assistant pédagogique AcaROBOTICS :
recherche des chunks pertinents + construction du prompt + appel au LLM.

Utilise l'API Gemini (Google) via le SDK actuel 'google-genai' —
GRATUITE, pas de carte bancaire requise.

Installation préalable :
    pip install google-genai chromadb --timeout 2000 --retries 10

Clé API gratuite : https://aistudio.google.com/apikey
Sous PowerShell, avant de lancer le script :
    $env:GOOGLE_API_KEY = "ta-clé-ici"
    python rag.py
"""

import os
import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()


CHROMA_DB_PATH = "chroma_db"
COLLECTION_NAME = "cours_acarobotics"
MODELE_EMBEDDINGS = "gemini-embedding-001"  # même modèle qu'à l'étape embeddings.py
MODELE_GENERATION = "gemini-3.6-flash"      # rapide et gratuit
NB_CHUNKS_A_RECUPERER = 4


def chercher_chunks_pertinents(question, client, collection, nb_resultats=NB_CHUNKS_A_RECUPERER):
    """
    Étape 1 et 2 : transforme la question en embedding via l'API Gemini,
    puis cherche les chunks les plus proches dans la base vectorielle Chroma.
    """
    embedding_question = client.models.embed_content(
        model=MODELE_EMBEDDINGS,
        contents=question,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
    ).embeddings[0].values

    resultats = collection.query(query_embeddings=[embedding_question], n_results=nb_resultats)

    chunks_trouves = resultats["documents"][0]
    sources = [meta["source"] for meta in resultats["metadatas"][0]]
    return chunks_trouves, sources


def construire_prompt(question, chunks_trouves):
    """
    Étape 3 : assemble l'instruction + le contexte (chunks trouvés) + la question,
    en un seul texte prêt à envoyer au LLM.
    """
    contexte = "\n\n---\n\n".join(chunks_trouves)

    prompt = f"""Tu es un assistant pédagogique pour des élèves qui apprennent la robotique et l'IA chez AcaROBOTICS.

Réponds à la question de l'élève UNIQUEMENT à partir du contexte ci-dessous.
Si le contexte ne contient pas la réponse, dis clairement que tu ne trouves pas cette information dans les cours, plutôt que d'inventer une réponse.
Réponds de façon claire et pédagogique, adaptée à un élève qui apprend.

Contexte (extrait des cours) :
{contexte}

Question de l'élève :
{question}

Réponse :"""

    return prompt


def generer_reponse(prompt, client):
    """
    Étape 4 : envoie le prompt au LLM via l'API Gemini et récupère la réponse générée.
    """
    reponse = client.models.generate_content(model=MODELE_GENERATION, contents=prompt)
    return reponse.text


def repondre_a_la_question(question, client):
    """Fonction complète : enchaîne les 4 étapes pour une question donnée."""
    client_chroma = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    collection = client_chroma.get_collection(name=COLLECTION_NAME)

    chunks_trouves, sources = chercher_chunks_pertinents(question, client, collection)
    prompt = construire_prompt(question, chunks_trouves)
    reponse = generer_reponse(prompt, client)

    return reponse, sources


if __name__ == "__main__":
    cle_api = os.environ.get("GOOGLE_API_KEY")
    if not cle_api:
        print("ERREUR : la variable d'environnement GOOGLE_API_KEY n'est pas définie.")
        print("Lance d'abord (PowerShell) : $env:GOOGLE_API_KEY = \"ta-clé-ici\"")
        exit(1)

    client = genai.Client(api_key=cle_api)

    print("=== Assistant pédagogique AcaROBOTICS ===")
    print("Tape ta question, ou 'quit' pour quitter.\n")

    while True:
        question = input("Ta question : ").strip()

        if question.lower() in ("quit", "exit", "q"):
            print("À bientôt !")
            break

        if not question:
            continue

        reponse, sources = repondre_a_la_question(question, client)

        print("\nRéponse :")
        print(reponse)
        print(f"\nSources utilisées : {set(sources)}\n")
        print("-" * 60 + "\n")
