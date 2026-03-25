# =============================================================================
# APPLICATION STREAMLIT — MODÉLISATION PRÉDICTIVE DU CHURN
# Auteur  : SORO Kartinnin Issouf
# Institut : INSSEDS | Master Professionnel Statistique, Économétrie, Data Science
# Année   : 2024-2025
# =============================================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import json
import os
import warnings
warnings.filterwarnings('ignore')

# ── Configuration de la page ──────────────────────────────────────────────────
st.set_page_config(
    page_title="Churn Predictor — Banque du Botswana",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS personnalisé ──────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Palette */
    :root {
        --navy : #1B2D4F;
        --gold : #C9A227;
        --green: #2ECC71;
        --red  : #E74C3C;
    }

    /* En-tête de la sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1B2D4F 0%, #2d4a7a 100%);
        color: white;
    }
    [data-testid="stSidebar"] * { color: white !important; }
    [data-testid="stSidebar"] .stSelectbox label,
    [data-testid="stSidebar"] .stSlider label,
    [data-testid="stSidebar"] .stNumberInput label { color: #f0c040 !important; }

    /* Métriques */
    [data-testid="metric-container"] {
        background: #f8f9fa;
        border-left: 4px solid #C9A227;
        border-radius: 8px;
        padding: 12px;
    }

    /* Titre principal */
    .main-title {
        font-size: 2.4rem;
        font-weight: 800;
        color: #1B2D4F;
        text-align: center;
        padding: 10px 0;
        border-bottom: 3px solid #C9A227;
        margin-bottom: 20px;
    }

    .section-title {
        font-size: 1.3rem;
        font-weight: 700;
        color: #1B2D4F;
        border-left: 5px solid #C9A227;
        padding-left: 10px;
        margin: 20px 0 10px 0;
    }

    /* Badge de risque */
    .risk-badge {
        font-size: 1.8rem;
        font-weight: 900;
        text-align: center;
        padding: 20px;
        border-radius: 12px;
        margin: 10px 0;
    }
    .risk-low    { background:#d4edda; color:#155724; }
    .risk-medium { background:#fff3cd; color:#856404; }
    .risk-high   { background:#f8d7da; color:#721c24; }
    .risk-urgent { background:#721c24; color:#fff; }

    /* Score gauge */
    .score-display {
        font-size: 3rem;
        font-weight: 900;
        text-align: center;
        color: #1B2D4F;
    }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# FONCTIONS UTILITAIRES
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_resource
def charger_modele():
    """Charge le modèle et le preprocessor depuis le dossier deployment/."""
    model_path = "deployment/final_model.pkl"
    prep_path  = "deployment/preprocessor.pkl"
    meta_path  = "deployment/final_metadata.json"

    if not os.path.exists(model_path):
        return None, None, None

    model       = joblib.load(model_path)
    preprocessor= joblib.load(prep_path)
    with open(meta_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return model, preprocessor, metadata


@st.cache_data
def charger_donnees():
    """Charge le CSV des clients avec leurs scores de risque."""
    csv_path = "deployment/clients_with_risk_scores.csv"
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)
    return None


def feature_engineering(df):
    """Applique le même feature engineering que lors de l'entraînement."""
    df = df.copy()
    df['Debt_to_Income']      = df['Outstanding Loans'] / (df['Income'] + 1)
    df['Complaints_per_Year'] = df['NumComplaints'] / (df['Customer Tenure'] / 12 + 1)
    df['Balance_per_Product'] = df['Balance'] / (df['NumOfProducts'] + 1)
    df['Composite_Score']     = (df['Credit Score'] * 0.4 +
                                  (df['Income'] / 1000) * 0.3 +
                                  df['Customer Tenure'] * 0.3)
    if 'Date of Birth' in df.columns:
        df['Age']         = 2025 - pd.to_datetime(df['Date of Birth']).dt.year
        df['Age_x_Income']= df['Age'] * df['Income'] / 10000
    return df


def predire_client(donnees_client, model, preprocessor):
    """Retourne le score de risque et la catégorie pour un client."""
    numeric_features = [
        'Income', 'Credit Score', 'Customer Tenure', 'Number of Dependents',
        'Outstanding Loans', 'Balance', 'NumOfProducts', 'NumComplaints',
        'Debt_to_Income', 'Complaints_per_Year', 'Balance_per_Product',
        'Composite_Score',
    ]
    categorical_features = [
        'Gender', 'Marital Status', 'Occupation',
        'Education Level', 'Customer Segment', 'Preferred Communication Channel',
    ]
    all_features = numeric_features + categorical_features

    df_client = pd.DataFrame([donnees_client])
    df_client = feature_engineering(df_client)

    # Colonnes manquantes → 0 / 'Unknown'
    for col in numeric_features:
        if col not in df_client.columns:
            df_client[col] = 0
    for col in categorical_features:
        if col not in df_client.columns:
            df_client[col] = 'Unknown'

    df_client = df_client[all_features]
    X_proc    = preprocessor.transform(df_client)
    proba     = model.predict_proba(X_proc)[0, 1]
    score     = int(proba * 1000)

    if score <= 249:
        categorie, action, couleur, emoji = "Très Faible", "Aucune action nécessaire",   "risk-low",    "🟢"
    elif score <= 499:
        categorie, action, couleur, emoji = "Faible",      "Suivi standard — newsletter", "risk-low",    "🟡"
    elif score <= 699:
        categorie, action, couleur, emoji = "Modéré",      "Offres personnalisées",        "risk-medium", "🟠"
    elif score <= 899:
        categorie, action, couleur, emoji = "Élevé",       "Intervention proactive — conseiller", "risk-high", "🔴"
    else:
        categorie, action, couleur, emoji = "Très Élevé",  "ACTION URGENTE — Équipe dédiée", "risk-urgent", "🚨"

    return {
        "probabilite" : proba,
        "score"       : score,
        "categorie"   : categorie,
        "action"      : action,
        "couleur"     : couleur,
        "emoji"       : emoji,
    }


def gauge_matplotlib(score):
    """Crée un graphique jauge pour le score de risque."""
    fig, ax = plt.subplots(figsize=(5, 2.8), subplot_kw=dict(aspect='equal'))
    fig.patch.set_facecolor('#f8f9fa')

    # Arcs de couleur
    zones = [
        (0,   0.25, '#2ecc71', 'Très Faible'),
        (0.25, 0.5,  '#f39c12', 'Faible'),
        (0.5,  0.7,  '#e67e22', 'Modéré'),
        (0.7,  0.9,  '#e74c3c', 'Élevé'),
        (0.9,  1.0,  '#922b21', 'Très Élevé'),
    ]
    theta_min, theta_max = 210, -30   # degrés

    for start, end, color, label in zones:
        t1 = np.radians(theta_min + start * (theta_max - theta_min))
        t2 = np.radians(theta_min + end   * (theta_max - theta_min))
        theta = np.linspace(t1, t2, 50)
        ax.fill_between(
            np.cos(theta), np.sin(theta),
            0.65 * np.cos(theta), 0.65 * np.sin(theta),
            color=color, alpha=0.85,
        )

    # Aiguille
    val_norm = score / 1000
    angle    = np.radians(theta_min + val_norm * (theta_max - theta_min))
    ax.annotate(
        '', xy=(0.7 * np.cos(angle), 0.7 * np.sin(angle)),
        xytext=(0, 0),
        arrowprops=dict(arrowstyle='->', color='#1B2D4F', lw=2.5),
    )
    ax.add_patch(plt.Circle((0, 0), 0.06, color='#1B2D4F', zorder=5))
    ax.text(0, -0.3, f"{score} / 1000", ha='center', va='center',
            fontsize=14, fontweight='bold', color='#1B2D4F')

    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-0.5, 1.1)
    ax.axis('off')
    plt.tight_layout(pad=0.2)
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR — NAVIGATION
# ══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## 🏦 Churn Predictor")
    st.markdown("**Banque fictive du Botswana**")
    st.markdown("---")

    page = st.radio(
        "Navigation",
        ["🏠 Accueil & KPI",
         "🔮 Prédiction individuelle",
         "📊 Tableau de bord",
         "📈 Analyse exploratoire",
         "🔗 Règles d'association",
         "ℹ️ À propos"],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown("**👤 Auteur**")
    st.markdown("SORO Kartinnin Issouf")
    st.markdown("INSSEDS — 2024/2025")


# ══════════════════════════════════════════════════════════════════════════════
# CHARGEMENT DES DONNÉES ET MODÈLE
# ══════════════════════════════════════════════════════════════════════════════

model, preprocessor, metadata = charger_modele()
df_clients = charger_donnees()


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — ACCUEIL & KPI
# ══════════════════════════════════════════════════════════════════════════════

if page == "🏠 Accueil & KPI":
    st.markdown('<div class="main-title">🏦 Modélisation Prédictive du Churn</div>', unsafe_allow_html=True)
    st.markdown(
        "*Système de scoring du risque de désabonnement — Banque fictive du Botswana — "
        "Machine Learning & Deep Learning*",
        unsafe_allow_html=False,
    )
    st.markdown("---")

    # ── KPI principaux ──
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("👥 Clients total",     "115 640",  "")
    col2.metric("🏆 Meilleur modèle",   "Rég. Log.",  "ROC-AUC = 1.0000")
    col3.metric("🚨 Clients à risque",  "14 079",   "12.2% du portefeuille")
    col4.metric("🎯 Recall",            "100 %",    "Aucun churner manqué")
    col5.metric("📊 Variables",         "667",      "après preprocessing")

    st.markdown("---")

    # ── Description du projet ──
    col_a, col_b = st.columns([3, 2])
    with col_a:
        st.markdown('<div class="section-title">📌 Objectif du projet</div>', unsafe_allow_html=True)
        st.markdown("""
Ce système prédit la probabilité de désabonnement (**churn**) de chaque client
bancaire et lui attribue un **score de risque de 0 à 1000**.

**Pipeline complet :**
- ✅ Nettoyage & Feature Engineering (6 nouvelles variables)
- ✅ Compétition de 8 modèles (7 ML + 1 Deep Learning)
- ✅ Optimisation GridSearchCV (Régression Logistique — C=10, L2)
- ✅ Règles d'association Apriori (1 023 itemsets fréquents)
- ✅ Score de risque personnalisé par client (0–1000)
        """)

    with col_b:
        st.markdown('<div class="section-title">📊 Répartition du risque</div>', unsafe_allow_html=True)
        categories = ['Très Faible', 'Faible', 'Modéré', 'Élevé', 'Très Élevé']
        valeurs    = [100484, 443, 326, 308, 14079]
        couleurs   = ['#2ecc71', '#27ae60', '#f1c40f', '#e67e22', '#e74c3c']

        fig, ax = plt.subplots(figsize=(5, 4))
        bars = ax.barh(categories, valeurs, color=couleurs, edgecolor='white', linewidth=0.8)
        ax.set_xlabel("Nombre de clients")
        ax.set_title("Clients par catégorie de risque", fontweight='bold')
        for bar, val in zip(bars, valeurs):
            ax.text(bar.get_width() + 300, bar.get_y() + bar.get_height()/2,
                    f"{val:,}", va='center', fontsize=9)
        ax.set_xlim(0, max(valeurs) * 1.15)
        ax.spines[['top', 'right']].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)

    # ── Statut du modèle ──
    st.markdown("---")
    st.markdown('<div class="section-title">⚙️ Statut du système</div>', unsafe_allow_html=True)

    if model is not None:
        st.success("✅ Modèle chargé et opérationnel — Régression Logistique optimisée (C=10, L2)")
        col1, col2, col3 = st.columns(3)
        col1.info(f"🏆 **Modèle :** {metadata.get('best_model', 'Régression Logistique')}")
        col2.info(f"📊 **ROC-AUC :** {metadata['final_performance'].get('roc_auc', 1.0):.4f}")
        col3.info(f"🎯 **Accuracy :** {metadata['final_performance'].get('accuracy', 0.9952):.4f}")
    else:
        st.warning("""
⚠️ **Fichiers modèle non trouvés.**

Placez les fichiers suivants dans un dossier **`deployment/`** à côté de `app.py` :
- `final_model.pkl`
- `preprocessor.pkl`
- `final_metadata.json`
- `clients_with_risk_scores.csv` *(optionnel — pour le tableau de bord)*
        """)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — PRÉDICTION INDIVIDUELLE
# ══════════════════════════════════════════════════════════════════════════════

elif page == "🔮 Prédiction individuelle":
    st.markdown('<div class="main-title">🔮 Prédiction du risque de churn</div>', unsafe_allow_html=True)

    if model is None:
        st.error("❌ Modèle non disponible. Vérifiez le dossier `deployment/`.")
        st.stop()

    st.markdown("Renseignez les informations du client pour obtenir son **score de risque (0–1000)**.")
    st.markdown("---")

    # ── Formulaire de saisie ──
    with st.form("form_client"):
        st.markdown("### 👤 Informations démographiques")
        col1, col2, col3 = st.columns(3)
        with col1:
            gender         = st.selectbox("Genre", ["Male", "Female"])
            marital_status = st.selectbox("Statut matrimonial", ["Single", "Married", "Divorced", "Widowed"])
            n_dependents   = st.number_input("Personnes à charge", 0, 5, 2)
        with col2:
            education      = st.selectbox("Niveau d'éducation",
                                          ["High School", "Bachelor's", "Master's", "PhD", "Other"])
            occupation     = st.text_input("Profession", "Teacher")
        with col3:
            segment        = st.selectbox("Segment client", ["Corporate", "SME", "Retail", "Premium"])
            channel        = st.selectbox("Canal communication préféré", ["Email", "Phone", "Online", "Branch"])

        st.markdown("### 💰 Informations financières")
        col4, col5, col6 = st.columns(3)
        with col4:
            income         = st.number_input("Revenu annuel (BWP)", 5000, 100000, 52000, step=1000)
            credit_score   = st.slider("Score de crédit", 300, 850, 650)
        with col5:
            balance        = st.number_input("Solde bancaire (BWP)", 0, 500000, 75000, step=1000)
            outstanding    = st.number_input("Prêts en cours (BWP)", 0, 200000, 20000, step=1000)
        with col6:
            num_products   = st.number_input("Nombre de produits", 1, 8, 2)
            tenure         = st.slider("Ancienneté (mois)", 1, 360, 24)

        st.markdown("### 📋 Comportement client")
        col7, col8 = st.columns(2)
        with col7:
            num_complaints = st.number_input("Nombre de réclamations", 0, 20, 1)
        with col8:
            st.info("ℹ️ Le solde bancaire et le nombre de réclamations sont les deux signaux prédictifs les plus forts.")

        submitted = st.form_submit_button("🔮 Calculer le score de risque", type="primary", use_container_width=True)

    # ── Résultat ──
    if submitted:
        donnees_client = {
            "Income"                          : income,
            "Credit Score"                    : credit_score,
            "Customer Tenure"                 : tenure,
            "Number of Dependents"            : n_dependents,
            "Outstanding Loans"               : outstanding,
            "Balance"                         : balance,
            "NumOfProducts"                   : num_products,
            "NumComplaints"                   : num_complaints,
            "Gender"                          : gender,
            "Marital Status"                  : marital_status,
            "Occupation"                      : occupation,
            "Education Level"                 : education,
            "Customer Segment"                : segment,
            "Preferred Communication Channel" : channel,
        }

        with st.spinner("Calcul en cours..."):
            resultat = predire_client(donnees_client, model, preprocessor)

        st.markdown("---")
        st.markdown("## 📊 Résultat de la prédiction")

        col_gauge, col_result = st.columns([1, 2])

        with col_gauge:
            fig_gauge = gauge_matplotlib(resultat["score"])
            st.pyplot(fig_gauge)

        with col_result:
            st.markdown(
                f'<div class="risk-badge {resultat["couleur"]}">'
                f'{resultat["emoji"]} {resultat["categorie"]}</div>',
                unsafe_allow_html=True,
            )
            st.metric("Score de risque", f"{resultat['score']} / 1000",
                      f"Probabilité de churn : {resultat['probabilite']:.2%}")
            st.info(f"**Action recommandée :** {resultat['action']}")

        # Détail des signaux
        st.markdown("### 🔍 Analyse des signaux clés")
        col_s1, col_s2, col_s3, col_s4 = st.columns(4)
        col_s1.metric("💰 Balance",       f"{balance:,.0f} BWP",
                      "Protecteur ✅" if balance > 50000 else "⚠️ Faible")
        col_s2.metric("📋 Réclamations",  num_complaints,
                      "✅ OK" if num_complaints < 3 else "🔴 Élevé")
        col_s3.metric("🏦 Produits",      num_products,
                      "✅ Multi-produit" if num_products >= 3 else "⚠️ Mono-produit")
        col_s4.metric("💳 Score crédit",  credit_score,
                      "✅ Bon" if credit_score > 600 else "🔴 Mauvais")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — TABLEAU DE BORD
# ══════════════════════════════════════════════════════════════════════════════

elif page == "📊 Tableau de bord":
    st.markdown('<div class="main-title">📊 Tableau de bord — Portefeuille clients</div>', unsafe_allow_html=True)

    if df_clients is None:
        st.warning("⚠️ Fichier `clients_with_risk_scores.csv` non trouvé dans `deployment/`.")
        st.stop()

    # ── Filtres ──
    col_f1, col_f2, col_f3 = st.columns(3)
    with col_f1:
        cat_filtre = st.multiselect(
            "Filtrer par catégorie de risque",
            ['Très Faible', 'Faible', 'Modéré', 'Élevé', 'Très Élevé'],
            default=['Élevé', 'Très Élevé'],
        )
    with col_f2:
        score_min, score_max = st.slider("Plage de score", 0, 1000, (700, 1000))
    with col_f3:
        if 'Gender' in df_clients.columns:
            genre_filtre = st.multiselect("Genre", df_clients['Gender'].unique().tolist(),
                                          default=df_clients['Gender'].unique().tolist())
        else:
            genre_filtre = []

    # ── Application des filtres ──
    df_filtre = df_clients.copy()
    if cat_filtre and 'Risk_Category' in df_filtre.columns:
        df_filtre = df_filtre[df_filtre['Risk_Category'].isin(cat_filtre)]
    if 'Risk_Score' in df_filtre.columns:
        df_filtre = df_filtre[(df_filtre['Risk_Score'] >= score_min) &
                               (df_filtre['Risk_Score'] <= score_max)]
    if genre_filtre and 'Gender' in df_filtre.columns:
        df_filtre = df_filtre[df_filtre['Gender'].isin(genre_filtre)]

    # ── KPI filtrés ──
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Clients sélectionnés",  f"{len(df_filtre):,}")
    if 'Churn Flag' in df_filtre.columns:
        col2.metric("Taux de churn",   f"{df_filtre['Churn Flag'].mean()*100:.1f}%")
    if 'Risk_Score' in df_filtre.columns:
        col3.metric("Score moyen",     f"{df_filtre['Risk_Score'].mean():.0f}")
        col4.metric("Score médian",    f"{df_filtre['Risk_Score'].median():.0f}")

    st.markdown("---")

    # ── Graphiques ──
    col_g1, col_g2 = st.columns(2)

    with col_g1:
        st.markdown("**Distribution des scores de risque**")
        fig, ax = plt.subplots(figsize=(6, 4))
        if 'Risk_Score' in df_filtre.columns:
            ax.hist(df_filtre['Risk_Score'], bins=30, color='#1B2D4F', alpha=0.8, edgecolor='white')
            ax.set_xlabel("Score de risque")
            ax.set_ylabel("Nombre de clients")
            ax.spines[['top', 'right']].set_visible(False)
        st.pyplot(fig)

    with col_g2:
        st.markdown("**Répartition par catégorie**")
        if 'Risk_Category' in df_filtre.columns:
            counts = df_filtre['Risk_Category'].value_counts()
            couleurs_map = {
                'Très Faible': '#2ecc71', 'Faible': '#27ae60',
                'Modéré': '#f1c40f', 'Élevé': '#e67e22', 'Très Élevé': '#e74c3c',
            }
            fig, ax = plt.subplots(figsize=(6, 4))
            cols = [couleurs_map.get(c, '#888') for c in counts.index]
            counts.plot(kind='bar', ax=ax, color=cols, edgecolor='white')
            ax.set_xticklabels(counts.index, rotation=30, ha='right')
            ax.set_ylabel("Nombre de clients")
            ax.spines[['top', 'right']].set_visible(False)
            st.pyplot(fig)

    # ── Tableau des clients à risque ──
    st.markdown("---")
    st.markdown("### 🚨 Clients prioritaires (exportable)")
    cols_affichage = [c for c in ['Income', 'Credit Score', 'Balance', 'NumComplaints',
                                   'NumOfProducts', 'Risk_Score', 'Risk_Category', 'Churn Flag']
                      if c in df_filtre.columns]
    df_display = df_filtre[cols_affichage].sort_values('Risk_Score', ascending=False).head(500)
    st.dataframe(df_display, use_container_width=True, height=350)

    # ── Export CSV ──
    csv = df_filtre.to_csv(index=False).encode('utf-8')
    st.download_button(
        "⬇️ Télécharger les clients filtrés (CSV)",
        data=csv,
        file_name="clients_risque_filtre.csv",
        mime="text/csv",
        type="primary",
    )


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — ANALYSE EXPLORATOIRE
# ══════════════════════════════════════════════════════════════════════════════

elif page == "📈 Analyse exploratoire":
    st.markdown('<div class="main-title">📈 Analyse Exploratoire des Données</div>', unsafe_allow_html=True)

    if df_clients is None:
        st.warning("⚠️ Fichier `clients_with_risk_scores.csv` non trouvé.")
        st.stop()

    # ── Distribution Churn ──
    st.markdown('<div class="section-title">Distribution du Churn Flag</div>', unsafe_allow_html=True)
    if 'Churn Flag' in df_clients.columns:
        col1, col2 = st.columns(2)
        with col1:
            counts = df_clients['Churn Flag'].value_counts()
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.bar(['Fidèle (0)', 'Churner (1)'], counts.values,
                   color=['#2ecc71', '#e74c3c'], edgecolor='white')
            for i, v in enumerate(counts.values):
                ax.text(i, v + 500, f"{v:,}", ha='center', fontweight='bold')
            ax.set_ylabel("Nombre de clients")
            ax.set_title("Distribution Churn Flag", fontweight='bold')
            ax.spines[['top', 'right']].set_visible(False)
            st.pyplot(fig)

        with col2:
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.pie(counts.values, labels=['Fidèle (87.8%)', 'Churn (12.2%)'],
                   colors=['#2ecc71', '#e74c3c'], autopct='%1.1f%%',
                   startangle=90, pctdistance=0.8)
            ax.set_title("Répartition des classes", fontweight='bold')
            st.pyplot(fig)

    # ── Corrélations ──
    st.markdown("---")
    st.markdown('<div class="section-title">Corrélations avec le Churn Flag</div>', unsafe_allow_html=True)

    num_cols = ['Income', 'Credit Score', 'Customer Tenure', 'Number of Dependents',
                'Outstanding Loans', 'Balance', 'NumOfProducts', 'NumComplaints']
    cols_dispo = [c for c in num_cols if c in df_clients.columns]

    if cols_dispo and 'Churn Flag' in df_clients.columns:
        corr = df_clients[cols_dispo + ['Churn Flag']].corr()['Churn Flag'].drop('Churn Flag').sort_values()
        fig, ax = plt.subplots(figsize=(9, 4))
        colors = ['#e74c3c' if v > 0 else '#2d7dd2' for v in corr.values]
        ax.barh(corr.index, corr.values, color=colors, edgecolor='white')
        ax.axvline(0, color='black', linewidth=0.8)
        ax.set_xlabel("Coefficient de corrélation de Pearson")
        ax.set_title("Corrélations avec le Churn Flag\n(rouge = facteur de risque | bleu = facteur protecteur)",
                     fontweight='bold')
        ax.spines[['top', 'right']].set_visible(False)
        st.pyplot(fig)

    # ── Analyse par variable ──
    st.markdown("---")
    st.markdown('<div class="section-title">Distribution par variable — Churn vs Non-Churn</div>', unsafe_allow_html=True)

    var_choisie = st.selectbox("Choisir une variable", cols_dispo)

    if var_choisie and 'Churn Flag' in df_clients.columns:
        fig, ax = plt.subplots(figsize=(9, 4))
        for churn_val, label, color in [(0, 'Fidèle', '#2d7dd2'), (1, 'Churner', '#e74c3c')]:
            subset = df_clients[df_clients['Churn Flag'] == churn_val][var_choisie].dropna()
            ax.hist(subset, bins=40, alpha=0.6, label=label, color=color, density=True)
        ax.set_xlabel(var_choisie)
        ax.set_ylabel("Densité")
        ax.set_title(f"Distribution de '{var_choisie}' par statut Churn", fontweight='bold')
        ax.legend()
        ax.spines[['top', 'right']].set_visible(False)
        st.pyplot(fig)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 5 — RÈGLES D'ASSOCIATION
# ══════════════════════════════════════════════════════════════════════════════

elif page == "🔗 Règles d'association":
    st.markdown('<div class="main-title">🔗 Règles d\'Association — Profils de Risque</div>', unsafe_allow_html=True)

    # ── Présentation ──
    st.markdown("""
**Algorithme Apriori** appliqué sur 38 variables binaires.
- Support minimum : **5%**
- Lift minimum : **1.2**
- **1 023 itemsets fréquents** → **5 règles retenues** pour le churn
    """)
    st.markdown("---")

    # ── Tableau des règles ──
    st.markdown('<div class="section-title">Top 5 règles d\'association pour le Churn</div>', unsafe_allow_html=True)

    regles = pd.DataFrame({
        "Antécédents"    : [
            "Mauvais Crédit + Beaucoup Plaintes",
            "Beaucoup de Plaintes",
            "Plaintes → Mauvais Crédit + Churn",
            "Mauvais Crédit Score",
            "Mauvais Crédit → Churn + Plaintes",
        ],
        "Conséquent"     : ["Churn"] * 5,
        "Support"        : [0.058, 0.085, 0.058, 0.088, 0.058],
        "Confiance"      : [0.250, 0.187, 0.128, 0.172, 0.113],
        "Lift"           : [2.053, 1.536, 1.447, 1.415, 1.333],
        "Niveau"         : ["🔴 TRÈS ÉLEVÉ", "🟠 ÉLEVÉ", "🟡 MODÉRÉ", "🟡 MODÉRÉ", "🟡 MODÉRÉ"],
    })

    st.dataframe(
        regles.style
              .background_gradient(subset=['Lift'], cmap='YlOrRd')
              .format({'Support': '{:.3f}', 'Confiance': '{:.3f}', 'Lift': '{:.3f}'}),
        use_container_width=True,
        hide_index=True,
    )

    # ── Visualisation ──
    st.markdown("---")
    col_v1, col_v2 = st.columns(2)

    with col_v1:
        st.markdown("**Support × Confiance (taille = Lift)**")
        fig, ax = plt.subplots(figsize=(6, 4))
        scatter = ax.scatter(
            regles['Support'], regles['Confiance'],
            s=regles['Lift'] * 300,
            c=regles['Lift'], cmap='YlOrRd', alpha=0.85, edgecolors='black', linewidth=0.8,
        )
        plt.colorbar(scatter, ax=ax, label='Lift')
        for i, row in regles.iterrows():
            ax.annotate(f"R{i+1}", (row['Support'], row['Confiance']),
                        textcoords="offset points", xytext=(6, 4), fontsize=9)
        ax.set_xlabel("Support")
        ax.set_ylabel("Confiance")
        ax.set_title("Cartographie des règles (Support × Confiance × Lift)", fontsize=10, fontweight='bold')
        ax.spines[['top', 'right']].set_visible(False)
        st.pyplot(fig)

    with col_v2:
        st.markdown("**Top 5 règles par Lift**")
        fig, ax = plt.subplots(figsize=(6, 4))
        labels  = [f"R{i+1}" for i in range(len(regles))]
        couleurs = ['#e74c3c', '#e67e22', '#f39c12', '#f1c40f', '#f0e68c']
        ax.barh(labels, regles['Lift'], color=couleurs, edgecolor='white')
        ax.axvline(1, color='gray', linestyle='--', linewidth=1, label='Lift = 1 (aucun effet)')
        for i, (bar, val) in enumerate(zip(ax.patches, regles['Lift'])):
            ax.text(val + 0.02, bar.get_y() + bar.get_height()/2,
                    f"{val:.3f}", va='center', fontsize=10, fontweight='bold')
        ax.set_xlabel("Lift")
        ax.set_title("Règles d'association — Lift", fontweight='bold')
        ax.legend(fontsize=8)
        ax.spines[['top', 'right']].set_visible(False)
        st.pyplot(fig)

    # ── Interprétation ──
    st.markdown("---")
    st.info("""
**📌 Interprétation de la règle N°1 (Lift = 2.053) :**

Un client présentant à la fois un **mauvais score de crédit** ET de **nombreuses réclamations**
a une probabilité de churn **2.05 fois supérieure** à la moyenne de la population.

➡️ Cette combinaison est le signal d'alarme le plus fort identifié dans le portefeuille client.
    """)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 6 — À PROPOS
# ══════════════════════════════════════════════════════════════════════════════

elif page == "ℹ️ À propos":
    st.markdown('<div class="main-title">ℹ️ À propos du projet</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
### 📋 Informations générales
| Champ           | Valeur |
|----------------|--------|
| **Auteur**      | SORO Kartinnin Issouf |
| **Formation**   | Master Pro. Statistique, Économétrie & Data Science |
| **Institut**    | INSSEDS |
| **Année**       | 2024 – 2025 |
| **Projet**      | Mini-Projet de Synthèse ML & Deep Learning |

### 🏦 Données
| Champ           | Valeur |
|----------------|--------|
| **Source**      | Kaggle (synthétique via Python Faker) |
| **Clients**     | 115 640 |
| **Variables**   | 25 (brutes) → 667 (après preprocessing) |
| **Cible**       | Churn Flag (0 = Fidèle / 1 = Churner) |
| **Déséquilibre**| 87.8% fidèles / 12.2% churners |
        """)

    with col2:
        st.markdown("""
### 🏆 Résultats du modèle
| Métrique        | Avant opt. | Après opt. |
|----------------|-----------|-----------|
| Accuracy        | 0.9895     | **0.9952** |
| Precision       | 0.9209     | **0.9624** |
| Recall          | 1.0000     | **1.0000** |
| F1-Score        | 0.9588     | **0.9809** |
| ROC-AUC         | 0.9999     | **1.0000** |

### ⚙️ Stack technique
- **Python 3.11+** | scikit-learn | XGBoost | TensorFlow/Keras
- **mlxtend** (Apriori) | pandas | numpy | matplotlib | seaborn
- **Streamlit** | joblib | GridSearchCV

### 📁 Artefacts déployés (`deployment/`)
- `final_model.pkl` — Régression Logistique (C=10, L2)
- `preprocessor.pkl` — Pipeline StandardScaler + OneHotEncoder
- `clients_with_risk_scores.csv` — 115 640 clients scorés
- `final_metadata.json` — Métadonnées complètes
        """)
