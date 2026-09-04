"""
Découpage de documents en chunks avec LangChain, pour le RAG de
l'assistant pédagogique AcaROBOTICS.

Détecte automatiquement si un fichier est un VRAI PDF (même s'il a
l'extension .txt, comme "Arduino_cours_2020.txt") et extrait le texte
correctement dans ce cas, au lieu de lire des données binaires comme
si c'était du texte.

Installation préalable :
    pip install langchain langchain-text-splitters pypdf --timeout 2000 --retries 10

Pour lancer ce script :
    python chunking.py
"""

import os
import json
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


def est_un_pdf(chemin_fichier):
    """
    Vérifie la signature binaire du fichier (les 5 premiers octets),
    peu importe son extension. Un vrai PDF commence toujours par %PDF-.
    """
    with open(chemin_fichier, "rb") as f:
        entete = f.read(5)
    return entete == b"%PDF-"


def extraire_texte_pdf(chemin_fichier):
    """Extrait le texte de toutes les pages d'un PDF."""
    lecteur = PdfReader(chemin_fichier)
    pages_texte = []
    for page in lecteur.pages:
        texte_page = page.extract_text() or ""
        pages_texte.append(texte_page)
    return "\n\n".join(pages_texte)


def extraire_texte_txt(chemin_fichier):
    """Lit un vrai fichier texte, en essayant plusieurs encodages."""
    for encodage in ("utf-8", "cp1252", "latin-1"):
        try:
            with open(chemin_fichier, "r", encoding=encodage) as f:
                return f.read()
        except UnicodeDecodeError:
            continue
    return None


def traiter_dossier_documents(dossier_source, fichier_sortie="chunks.json"):
    """
    Lit tous les fichiers .txt d'un dossier (PDF renommés ou vrais
    fichiers texte, détectés automatiquement), les découpe en chunks
    avec LangChain, et sauvegarde le résultat dans un fichier JSON.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    tous_les_chunks = []

    for nom_fichier in os.listdir(dossier_source):
        extension = nom_fichier.lower()
        if not (extension.endswith(".txt") or extension.endswith(".pdf")):
            continue

        chemin = os.path.join(dossier_source, nom_fichier)

        if est_un_pdf(chemin):
            print(f"{nom_fichier} détecté comme un PDF (malgré l'extension .txt) — extraction PDF")
            texte = extraire_texte_pdf(chemin)
        else:
            texte = extraire_texte_txt(chemin)

        if not texte or not texte.strip():
            print(f"Impossible d'extraire du texte de {nom_fichier} — fichier ignoré.")
            continue

        chunks = splitter.split_text(texte)

        for i, chunk in enumerate(chunks):
            tous_les_chunks.append({
                "source": nom_fichier,
                "chunk_id": f"{nom_fichier}_{i}",
                "texte": chunk,
            })

        print(f"{nom_fichier} -> {len(chunks)} chunks")

    with open(fichier_sortie, "w", encoding="utf-8") as f:
        json.dump(tous_les_chunks, f, ensure_ascii=False, indent=2)

    print(f"\nTotal : {len(tous_les_chunks)} chunks sauvegardés dans '{fichier_sortie}'")
    return tous_les_chunks


if __name__ == "__main__":
    DOSSIER_DOCUMENTS = "documents"

    if not os.path.exists(DOSSIER_DOCUMENTS):
        os.makedirs(DOSSIER_DOCUMENTS)
        print(f"Dossier '{DOSSIER_DOCUMENTS}' créé — mets-y tes fichiers puis relance ce script.")
    else:
        traiter_dossier_documents(DOSSIER_DOCUMENTS)