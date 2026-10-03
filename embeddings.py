"""
Génération des embeddings et stockage dans une base vectorielle Chroma,
pour le RAG de l'assistant pédagogique AcaROBOTICS.

Utilise l'API Gemini (Google) via le SDK actuel 'google-genai' —
GRATUITE, pas de carte bancaire requise, pas de modèle local à télécharger.

Installation préalable :
    pip install google-genai chromadb --timeout 2000 --retries 10

Clé API gratuite : https://aistudio.google.com/apikey
Sous PowerShell, avant de lancer le script :
    $env:GOOGLE_API_KEY = "ta-clé-ici"
    python embeddings.py
"""

import os
import json
import time
import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()


CHUNKS_PATH = "chunks.json"
CHROMA_DB_PATH = "chroma_db"
COLLECTION_NAME = "cours_acarobotics"
MODELE_EMBEDDINGS = "gemini-embedding-001"


def charger_chunks(chemin=CHUNKS_PATH):
    with open(chemin, "r", encoding="utf-8") as f:
        return json.load(f)


def generer_embeddings_gemini(textes, client, fichier_checkpoint="embeddings_checkpoint.json", taille_lot=25):
    """
    Génère les embeddings via l'API Gemini, PAR LOTS (plusieurs textes
    envoyés dans une seule requête) plutôt qu'un par un — ça réduit le
    nombre de requêtes API d'un facteur ~25, ce qui évite d'épuiser le
    quota gratuit journalier (1000 requêtes/jour).

    Inclut aussi :
    - reprise automatique si le script a déjà tourné partiellement avant
    - 3 tentatives par lot en cas de coupure réseau ou de quota temporaire,
      avec pause croissante entre les tentatives
    - sauvegarde du progrès après chaque lot
    """
    if os.path.exists(fichier_checkpoint):
        with open(fichier_checkpoint, "r", encoding="utf-8") as f:
            tous_les_embeddings = json.load(f)
        print(f"Checkpoint trouvé : reprise à partir de {len(tous_les_embeddings)}/{len(textes)}")
    else:
        tous_les_embeddings = []

    debut = len(tous_les_embeddings)

    for i in range(debut, len(textes), taille_lot):
        lot = textes[i:i + taille_lot]

        for tentative in range(3):
            try:
                resultat = client.models.embed_content(
                    model=MODELE_EMBEDDINGS,
                    contents=lot,
                    config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
                )
                embeddings_lot = [e.values for e in resultat.embeddings]
                tous_les_embeddings.extend(embeddings_lot)
                break
            except Exception as erreur:
                attente = (tentative + 1) * 15
                print(f"  Erreur sur le lot {i}-{i+len(lot)} (tentative {tentative+1}/3) : {erreur}")
                print(f"  Nouvelle tentative dans {attente}s...")
                time.sleep(attente)
        else:
            print(f"  Échec définitif sur le lot {i}-{i+len(lot)} après 3 tentatives — arrêt.")
            print(f"  Relance simplement le script, il reprendra à partir d'ici grâce au checkpoint.")
            with open(fichier_checkpoint, "w", encoding="utf-8") as f:
                json.dump(tous_les_embeddings, f)
            raise SystemExit(1)

        print(f"  Embeddings générés : {len(tous_les_embeddings)}/{len(textes)}")
        with open(fichier_checkpoint, "w", encoding="utf-8") as f:
            json.dump(tous_les_embeddings, f)

        time.sleep(2)  # pause entre lots pour rester dans les limites du plan gratuit

    return tous_les_embeddings


def construire_base_vectorielle(client):
    chunks = charger_chunks()
    print(f"{len(chunks)} chunks chargés depuis {CHUNKS_PATH}")

    if len(chunks) == 0:
        print("Aucun chunk à traiter — vérifie que chunking.py a bien tourné avant.")
        return

    textes = [chunk["texte"] for chunk in chunks]

    print("Génération des embeddings via l'API Gemini (gratuite)...")
    embeddings = generer_embeddings_gemini(textes, client)

    client_chroma = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    collection = client_chroma.get_or_create_collection(name=COLLECTION_NAME)

    collection.add(
        ids=[chunk["chunk_id"] for chunk in chunks],
        embeddings=embeddings,
        documents=textes,
        metadatas=[{"source": chunk["source"]} for chunk in chunks],
    )

    print(f"\n{len(chunks)} chunks indexés dans la base vectorielle '{CHROMA_DB_PATH}'")
    print(f"Collection : '{COLLECTION_NAME}'")


def tester_recherche(question, client, nb_resultats=3):
    client_chroma = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    collection = client_chroma.get_collection(name=COLLECTION_NAME)

    embedding_question = client.models.embed_content(
        model=MODELE_EMBEDDINGS,
        contents=question,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
    ).embeddings[0].values

    resultats = collection.query(query_embeddings=[embedding_question], n_results=nb_resultats)

    print(f"\n=== Résultats pour : '{question}' ===")
    for i, doc in enumerate(resultats["documents"][0]):
        source = resultats["metadatas"][0][i]["source"]
        print(f"\n[{i+1}] (source : {source})")
        print(doc[:300], "...")


if __name__ == "__main__":
    cle_api = os.environ.get("GOOGLE_API_KEY")
    if not cle_api:
        print("ERREUR : la variable d'environnement GOOGLE_API_KEY n'est pas définie.")
        print("Lance d'abord (PowerShell) : $env:GOOGLE_API_KEY = \"ta-clé-ici\"")
        exit(1)

    client = genai.Client(api_key=cle_api)

    construire_base_vectorielle(client)
    tester_recherche("Comment fonctionne un capteur ultrason ?", client)
