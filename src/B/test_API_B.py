import pytest
from httpx import AsyncClient
import pandas as pd
from API_B import app 

@pytest.mark.asyncio
async def test_predictions_structure():
    """Vérifie que /predictions retourne le bon format de dictionnaire imbriqué."""
    async with AsyncClient(app=app, base_url="http://test") as ac:
        response = await ac.get("/predictions")
        
    assert response.status_code == 200
    data = response.json()
    
    if data: # Si le dictionnaire n'est pas vide
        first_sid = list(data.keys())[0]
        # Vérifie que la clé est un ID station (stringifié par le JSON)
        assert first_sid.isdigit()
        # Vérifie la présence des variables
        assert any(var in data[first_sid] for var in ["mecha", "ebike"])

@pytest.mark.asyncio
async def test_history_consistency():
    """Vérifie que /history respecte les filtres de station et de variable."""
    params = {"station_ids": [1025], "variable": "mecha", "max_days": 1}
    async with AsyncClient(app=app, base_url="http://test") as ac:
        response = await ac.get("/history", params=params)
        
    assert response.status_code == 200
    data = response.json()
    
    if data:
        assert "1025" in data
        assert "mecha" in data["1025"]
        assert "ebike" not in data["1025"]

@pytest.mark.asyncio
async def test_interpret_vs_prediction_numerical():
    """
    CRUCIAL : Vérifie que la somme du Waterfall est égale à la valeur 
    stockée dans le tableau de prédiction global.
    """
    station_test = 1025
    var_test = "mecha"
    horizon_idx = 0 # Premier pas (T+10min)
    
    async with AsyncClient(app=app, base_url="http://test") as ac:
        # 1. On récupère la valeur brute depuis /predictions
        resp_pred = await ac.get("/predictions", params={"station_ids": [station_test], "variable": var_test})
        # 2. On récupère la décomposition depuis /interpret
        resp_interp = await ac.get("/interpret", params={"station_id": station_test, "variable": var_test, "horizon_index": horizon_idx})

    assert resp_pred.status_code == 200
    assert resp_interp.status_code == 200
    
    data_pred = resp_pred.json()
    data_interp = resp_interp.json()
    
    if str(station_test) in data_pred:
        # Extraction de la première valeur de prédiction (T+10min)
        # On trie les clés (timestamps) pour prendre la première
        timestamps = sorted(data_pred[str(station_test)][var_test].keys())
        val_pred_brute = data_pred[str(station_test)][var_test][timestamps[horizon_idx]]
        
        # Valeur TOTAL_PRED calculée par le waterfall
        val_interpret = data_interp["decomposition"]["TOTAL_PRED"]
        
        # Comparaison avec une tolérance pour les arrondis flottants
        assert pytest.approx(val_pred_brute, abs=1e-2) == val_interpret

@pytest.mark.asyncio
async def test_health_check():
    """Vérifie que le service de monitoring répond."""
    async with AsyncClient(app=app, base_url="http://test") as ac:
        response = await ac.get("/health")
    
    assert response.status_code == 200
    assert response.json()["status"] in ["OK", "DELAYED"]