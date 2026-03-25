# 🚀 GUIDE DE DÉPLOIEMENT STREAMLIT
## Projet : Modélisation Prédictive du Churn — SORO Kartinnin Issouf

---

## 📁 STRUCTURE DES FICHIERS REQUIS

```
mon_projet_churn/
│
├── app.py                          ← Application Streamlit (fichier principal)
├── requirements.txt                ← Dépendances Python
│
└── deployment/                     ← Dossier des artefacts du modèle
    ├── final_model.pkl             ← Modèle Régression Logistique optimisé
    ├── preprocessor.pkl            ← Pipeline de preprocessing
    ├── final_metadata.json         ← Métadonnées du projet
    └── clients_with_risk_scores.csv ← Dataset avec scores (optionnel, 22 MB)
```

---

## ✅ OPTION 1 — DÉPLOIEMENT LOCAL (tester d'abord)

### Étape 1 : Préparer l'environnement
```bash
# Créer un dossier de projet
mkdir mon_projet_churn
cd mon_projet_churn

# Copier app.py et requirements.txt dans ce dossier
# Copier le dossier deployment/ avec les fichiers .pkl et .json
```

### Étape 2 : Installer les dépendances
```bash
# Créer un environnement virtuel (recommandé)
python -m venv venv

# Activer l'environnement
# Sur Windows :
venv\Scripts\activate
# Sur Mac/Linux :
source venv/bin/activate

# Installer les packages
pip install -r requirements.txt
```

### Étape 3 : Lancer l'application
```bash
streamlit run app.py
```
L'application s'ouvre automatiquement sur http://localhost:8501

---

## ☁️ OPTION 2 — DÉPLOIEMENT SUR STREAMLIT CLOUD (gratuit, recommandé)

### Étape 1 : Créer un compte GitHub
- Aller sur https://github.com et créer un compte (gratuit)

### Étape 2 : Créer un nouveau repository GitHub
1. Cliquer sur "+" → "New repository"
2. Nom : `churn-predictor-botswana` (ou autre)
3. Visibilité : **Public** (requis pour Streamlit Cloud gratuit)
4. Cliquer "Create repository"

### Étape 3 : Uploader les fichiers sur GitHub
**Méthode simple (sans Git) :**
1. Sur la page du repository, cliquer "uploading an existing file"
2. Glisser-déposer dans cet ordre :
   - `app.py`
   - `requirements.txt`
   - Créer le dossier `deployment/` → uploader les 3 fichiers `.pkl`, `.json`
   - (Optionnel) `deployment/clients_with_risk_scores.csv`

⚠️ **ATTENTION :** Le fichier `clients_with_risk_scores.csv` fait ~22 MB.
Si trop grand → utiliser Git LFS ou ne pas l'inclure (le tableau de bord sera désactivé).

**Méthode Git (terminal) :**
```bash
cd mon_projet_churn
git init
git add app.py requirements.txt deployment/
git commit -m "Initial commit — Churn Predictor"
git branch -M main
git remote add origin https://github.com/VOTRE_USERNAME/churn-predictor-botswana.git
git push -u origin main
```

### Étape 4 : Déployer sur Streamlit Cloud
1. Aller sur https://share.streamlit.io
2. Se connecter avec GitHub
3. Cliquer "New app"
4. Remplir :
   - **Repository :** VOTRE_USERNAME/churn-predictor-botswana
   - **Branch :** main
   - **Main file path :** app.py
5. Cliquer "Deploy!"

⏱️ Premier déploiement : ~3 à 5 minutes
🔗 URL générée : https://VOTRE_USERNAME-churn-predictor-botswana-app-XXXX.streamlit.app

---

## 🐳 OPTION 3 — DÉPLOIEMENT AVEC DOCKER (avancé)

### Créer un Dockerfile
```dockerfile
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .
COPY deployment/ deployment/

EXPOSE 8501

CMD ["streamlit", "run", "app.py",
     "--server.port=8501",
     "--server.address=0.0.0.0",
     "--server.headless=true"]
```

### Construire et lancer
```bash
docker build -t churn-predictor .
docker run -p 8501:8501 churn-predictor
```
→ Accessible sur http://localhost:8501

---

## 🔧 RÉSOLUTION DES PROBLÈMES FRÉQUENTS

### ❌ "Modèle non disponible" (page Accueil)
→ Vérifier que les fichiers `.pkl` et `.json` sont bien dans `deployment/`
→ Vérifier que le chemin est correct : `deployment/final_model.pkl`

### ❌ Erreur "ModuleNotFoundError"
→ Vérifier que requirements.txt est correct
→ Relancer : `pip install -r requirements.txt`

### ❌ Erreur de préprocessing (colonnes manquantes)
→ Le modèle a été entraîné avec les colonnes `Age` et `Age_x_Income`
→ Si ces colonnes manquent, des valeurs par défaut (0) sont utilisées
→ Les prédictions restent valides

### ❌ Fichier CSV trop lourd pour GitHub (>100 MB)
→ Utiliser Git LFS : `git lfs track "*.csv"`
→ Ou désactiver la page "Tableau de bord" dans app.py

### ⚠️ Lenteur sur Streamlit Cloud (plan gratuit)
→ Normal pour le premier chargement (cold start ~30 sec)
→ @st.cache_resource et @st.cache_data réduisent les rechargements suivants

---

## 📊 PAGES DE L'APPLICATION

| Page | Description |
|------|-------------|
| 🏠 Accueil & KPI | Vue d'ensemble, métriques clés, statut du modèle |
| 🔮 Prédiction individuelle | Formulaire de saisie + score de risque + jauge |
| 📊 Tableau de bord | Filtres, graphiques, export CSV des clients filtrés |
| 📈 Analyse exploratoire | Distribution Churn, corrélations, histogrammes |
| 🔗 Règles d'association | Top 5 règles Apriori, visualisations |
| ℹ️ À propos | Infos projet, stack technique, résultats modèle |

---

## 💡 CONSEILS POUR ALLER PLUS LOIN

1. **Ajouter une authentification** :
   ```python
   # Dans app.py, ajouter en haut :
   import streamlit_authenticator as stauth
   ```

2. **Connecter à une base de données** :
   ```python
   import sqlalchemy
   engine = sqlalchemy.create_engine("postgresql://...")
   df = pd.read_sql("SELECT * FROM clients", engine)
   ```

3. **Ajouter des alertes email** :
   ```python
   import smtplib
   # Envoyer un email automatique pour les clients score > 900
   ```

4. **Utiliser les Secrets Streamlit** (pour les variables sensibles) :
   - Dans Streamlit Cloud → Settings → Secrets
   - Ajouter : `DB_PASSWORD = "xxx"`
   - Dans app.py : `st.secrets["DB_PASSWORD"]`

---

*SORO Kartinnin Issouf — INSSEDS 2024/2025*
