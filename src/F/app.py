import streamlit as st
import requests
import pandas as pd

# L'URL de base de l'API à travers le réseau Docker
API_URL = "http://container_b:8000"

st.set_page_config(page_title="Vélib Predictor", layout="wide")

st.title("🚲 Tableau de bord Vélib MLOps")

# 1. Vérification du statut de l'API (Monitoring)
st.sidebar.header("Monitoring Système")
try:
    response = requests.get(f"{API_URL}/health")
    if response.status_code == 200:
        health_data = response.json()
        status = health_data.get("status", "Inconnu")
        # Affichage selon le statut (OK ou DELAYED) d'après la spec
        if status == "OK":
            st.sidebar.success(f"Statut Backend : {status}")
        else:
            st.sidebar.warning(f"Statut Backend : {status}")
            
        st.sidebar.metric("Data Lag (secondes)", health_data.get("data_lag_seconds", 0))
    else:
        st.sidebar.error("Erreur de connexion à l'API")
except Exception as e:
    st.sidebar.error(f"API injoignable : {e}")

# 2. Section de test pour récupérer des prédictions
st.subheader("Test de récupération des prédictions")
station_id = st.number_input("Entrez un ID de station (ex: 1025)", value=1025)

if st.button("Récupérer les prédictions (2h max)"):
    try:
        # On interroge l'endpoint d'Eric avec un horizon de 120 minutes
        pred_response = requests.get(f"{API_URL}/predictions?station_ids={station_id}&horizon_max=120")
        if pred_response.status_code == 200:
            data = pred_response.json()
            st.json(data) # On affiche le JSON brut pour le moment pour valider le parsing
        else:
            st.error(f"Erreur API : {pred_response.status_code}")
    except Exception as e:
        st.error(f"Impossible de récupérer les données : {e}")