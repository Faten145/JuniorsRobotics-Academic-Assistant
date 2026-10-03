"""
Entraînement du classificateur d'intention pour l'assistant pédagogique AcaROBOTICS.

Modèle : TF-IDF + Régression Logistique, avec tracking MLflow.

Installation préalable (une seule fois) :
    pip install scikit-learn mlflow pandas

Pour lancer ce script :
    python train_classificateur.py

Pour voir les résultats dans l'interface MLflow après l'exécution :
    mlflow ui
    puis ouvrir http://localhost:5000 dans le navigateur
"""

import os
import shutil
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline

# Utilise une base sqlite plutôt que le dossier ./mlruns par défaut,
# car le Model Registry MLflow nécessite un backend base de données
# (voir https://mlflow.org/docs/latest/ml/tracking/backend-stores/)
mlflow.set_tracking_uri("sqlite:///mlflow.db")


# ---------------------------------------------------------------------------
# 1. Chargement des données
# ---------------------------------------------------------------------------
DATA_PATH = "dataset_intentions_assistant_pedagogique.csv"

df = pd.read_csv(DATA_PATH)
print(f"Dataset chargé : {len(df)} exemples, {df['categorie'].nunique()} catégories")
print(df["categorie"].value_counts(), "\n")

X = df["question"]
y = df["categorie"]

# Séparation train/test : 80% pour entraîner, 20% pour évaluer
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


# ---------------------------------------------------------------------------
# 2. Pipeline : TF-IDF (texte -> nombres) + Régression Logistique
# ---------------------------------------------------------------------------
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("clf", LogisticRegression(max_iter=1000)),
])


# ---------------------------------------------------------------------------
# 3. Entraînement, évaluation et tracking MLflow
# ---------------------------------------------------------------------------
mlflow.set_experiment("classificateur_intention_assistant_pedagogique")

with mlflow.start_run(run_name="regression_logistique"):
    # Entraînement
    pipeline.fit(X_train, y_train)

    # Évaluation sur les données de test (jamais vues à l'entraînement)
    y_pred = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    rapport = classification_report(y_test, y_pred, zero_division=0)
    matrice = confusion_matrix(y_test, y_pred, labels=sorted(y.unique()))

    print("--- Régression Logistique ---")
    print(f"Accuracy : {accuracy:.3f}\n")
    print(rapport)
    print("Matrice de confusion (lignes = vraies catégories, colonnes = prédictions) :")
    print(f"Catégories dans l'ordre : {sorted(y.unique())}")
    print(matrice)

    # Paramètres et métriques trackés dans MLflow
    mlflow.log_param("modele", "regression_logistique")
    mlflow.log_param("nb_exemples_train", len(X_train))
    mlflow.log_param("nb_exemples_test", len(X_test))
    mlflow.log_metric("accuracy", accuracy)

    # Sauvegarde du modèle entraîné (pipeline complet : TF-IDF + classifieur)
    # ET enregistrement dans le Model Registry (registered_model_name)
    # -> crée une nouvelle version à chaque exécution de ce script
    # pip_requirements explicite évite que MLflow scanne tous les packages
    # installés pour deviner les dépendances (étape lente et parfois bloquante)
    mlflow.sklearn.log_model(
        pipeline,
        artifact_path="model",
        registered_model_name="classificateur_intention_acarobotics",
        pip_requirements=["scikit-learn", "pandas"],
    )

print("\nModèle entraîné et enregistré dans MLflow.")
print("Lance 'mlflow ui' pour visualiser les détails du run.")

# Export supplémentaire dans un dossier autonome, SANS dépendance à
# mlruns/mlflow.db : évite le problème des chemins absolus Windows
# enregistrés par MLflow, qui ne fonctionnent plus une fois copiés
# dans un conteneur Linux. C'est ce dossier que l'API chargera.
DOSSIER_EXPORT = "model_export"
if os.path.exists(DOSSIER_EXPORT):
    shutil.rmtree(DOSSIER_EXPORT)
mlflow.sklearn.save_model(pipeline, path=DOSSIER_EXPORT, pip_requirements=["scikit-learn", "pandas"])
print(f"Modèle aussi exporté dans '{DOSSIER_EXPORT}/' (portable, utilisé par l'API).")


# ---------------------------------------------------------------------------
# 4. Petit test manuel : essaie le modèle sur quelques questions inventées
# ---------------------------------------------------------------------------
questions_test = [
    "Comment fonctionne un capteur de distance ?",
    "Vous pouvez me donner un exercice sur les moteurs ?",
    "Mon code Python affiche une erreur bizarre",
    "Le centre est ouvert le samedi ?",
]

print("\n=== Test manuel sur des questions inédites ===")
for question in questions_test:
    prediction = pipeline.predict([question])[0]
    print(f"'{question}' -> {prediction}")