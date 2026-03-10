import os
import pandas as pd
import numpy as np
import logging
import tempfile
import shutil
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Optional, Any
import requests


def update_seasonal_mean(
    station_id: int, 
    SM_df: pd.DataFrame, 
    context_df: pd.DataFrame, 
    data_path: str,
    demi_vie_jours: int = 90
) -> tuple[pd.DataFrame, dict]:
    """
    Met à jour les statistiques saisonnières d'une station spécifique dans la table globale SM_df.
    Utilise une pondération exponentielle dégressive (le poids diminue de 50% tous les 'demi_vie_jours').
    """
    file_path = os.path.join(data_path, f"station_{int(station_id)}.parquet")
    
    if not os.path.exists(file_path):
        return SM_df, {"status": "error", "message": f"Fichier introuvable pour la station {station_id}"}

    # 1. Chargement et préparation
    df = pd.read_parquet(file_path)
    
    # On écarte les données où la station est en panne
    df = df[df["is_OK"] != 0].copy()
    
    if df.empty:
        return SM_df, {"status": "skipped", "message": "Aucune donnée valide (is_OK=1) pour cette station"}

    # Ajout du contexte (hour, weekday, is_holiday, is_special)
    df = pd.merge(df, context_df[['interval', 'hour', 'weekday', 'holiday', 'special_day']], on='interval', how='inner')

    # 2. Calcul des poids exponentiels
    # La formule : Poids = exp(-lambda * jours_ecoules)
    # lambda = ln(2) / demi_vie
    lam = np.log(2) / demi_vie_jours
    max_date = df["interval"].max()
    jours_ecoules = (max_date - df["interval"]).dt.total_seconds() / (24 * 3600)
    df["weight"] = np.exp(-lam * jours_ecoules)

    # Fonction interne pour calculer rapidement la moyenne pondérée
    def calc_weighted_mean(data, group_cols, y_col):
        tmp = data[group_cols + [y_col, "weight"]].copy()
        tmp["wx"] = tmp[y_col] * tmp["weight"]
        agg = tmp.groupby(group_cols)[["wx", "weight"]].sum()
        result = (agg["wx"] / agg["weight"]).rename(f"{y_col}_SM").reset_index()
        # Force les colonnes de groupage au même type que dans grid (int64)
        for col in group_cols:
            result[col] = result[col].astype("int64")
        return result

    # 3. Création des grilles d'agrégation
    mask_normal = (df["special_day"] == 0) & (df["holiday"] == 0)
    mask_special = (df["special_day"] == 1)
    mask_vacance = (df["special_day"] == 0) & (df["holiday"] == 1)

    y_vars = ['mecha_mean', 'ebike_mean']
    stats = {}

    for y in y_vars:
        stats[y] = {
            "normal_hw": calc_weighted_mean(df[mask_normal], ["hour", "weekday"], y),
            "normal_h": calc_weighted_mean(df[mask_normal], ["hour"], y),
            "special_h": calc_weighted_mean(df[mask_special], ["hour"], y),
            "vacance_h": calc_weighted_mean(df[mask_vacance], ["hour"], y),
            "global_h": calc_weighted_mean(df, ["hour"], y)
        }

    # 4. Génération de la grille complète Lookup pour la station (24 * 7 * 2 * 2 = 672 lignes)
    grid = pd.MultiIndex.from_product(
        [range(24), range(7), [0, 1], [0, 1]], 
        names=["hour", "weekday", "holiday", "special_day"]
    ).to_frame(index=False)
    grid.insert(0, "station_id", station_id)

    # 5. Application des règles et Fallbacks
    for y in y_vars:
        y_sm = f"{y}_SM"
        
        # Jointures pour récupérer les stats calculées
        # NOTE : ne pas pré-créer y_sm avant le merge pour éviter collision _x/_y
        grid = grid.merge(stats[y]["normal_hw"], on=["hour", "weekday"], how="left")
        grid = grid.merge(stats[y]["normal_h"].rename(columns={y_sm: f"{y}_norm_h"}),   on="hour", how="left")
        grid = grid.merge(stats[y]["special_h"].rename(columns={y_sm: f"{y}_spec_h"}),  on="hour", how="left")
        grid = grid.merge(stats[y]["vacance_h"].rename(columns={y_sm: f"{y}_vac_h"}),   on="hour", how="left")
        grid = grid.merge(stats[y]["global_h"].rename(columns={y_sm: f"{y}_glob_h"}),   on="hour", how="left")

        # Forcer float64 natif (évite Float64 nullable issu du merge)
        for col in [y_sm, f"{y}_norm_h", f"{y}_spec_h", f"{y}_vac_h", f"{y}_glob_h"]:
            if col in grid.columns:
                grid[col] = grid[col].astype("float64")

        # Règle Normal : priorité hw, fallback h
        cond_norm = (grid["special_day"] == 0) & (grid["holiday"] == 0)
        grid.loc[cond_norm, y_sm] = grid.loc[cond_norm, y_sm].fillna(grid.loc[cond_norm, f"{y}_norm_h"])

        # Règle Spécial
        cond_spec = (grid["special_day"] == 1)
        grid.loc[cond_spec, y_sm] = grid.loc[cond_spec, y_sm].fillna(grid.loc[cond_spec, f"{y}_spec_h"])

        # Règle Vacance
        cond_vac = (grid["special_day"] == 0) & (grid["holiday"] == 1)
        grid.loc[cond_vac, y_sm] = grid.loc[cond_vac, y_sm].fillna(grid.loc[cond_vac, f"{y}_vac_h"])

        # Fallback global ultime
        grid[y_sm] = grid[y_sm].fillna(grid[f"{y}_glob_h"])

        # Nettoyage des colonnes temporaires
        cols_to_drop = [c for c in grid.columns if c.startswith(f"{y}_") and c != y_sm]
        grid = grid.drop(columns=cols_to_drop)

    # 6. Mise à jour du référentiel global SM_df
    # On supprime les anciennes données de cette station et on concatène les nouvelles
    if not SM_df.empty:
        SM_df = SM_df[SM_df["station_id"] != station_id]
        
    SM_df = pd.concat([SM_df, grid], ignore_index=True)

    summary = {
        "status": "success",
        "station_id": station_id,
        "rows_analyzed": len(df),
        "min_weight_applied": round(df["weight"].min(), 4) # Indicateur de la "profondeur" de l'historique
    }

    return SM_df, summary




# Coordonnées Paris (utilisées par One Call API qui ne supporte pas q=ville)
PARIS_LAT = 48.8566
PARIS_LON = 2.3522
ONECALL_TIMEMACHINE_ENDPOINT = "https://api.openweathermap.org/data/3.0/onecall/timemachine"


def fetch_paris_historical(
    date: datetime,
    api_key: Optional[str] = None
) -> pd.DataFrame:
    """
    Récupère les données météo horaires historiques pour Paris via
    One Call API 3.0 /timemachine (un appel = un jour complet, pas horaire natif).

    Retourne un DataFrame avec les colonnes :
      - interval  : datetime heure pleine (UTC, sans timezone)
      - temp      : température ressentie feels_like (°C) — fourni directement par OWM
      - humidity  : humidité (Int32)
      - wind_kmh  : vent (km/h)

    Paramètre :
        date    : n'importe quel jour passé (jusqu'à 5 jours en arrière recommandé,
                  techniquement depuis 1979)
        api_key : clé One Call API 3.0 (plan "One Call by Call", 1000 appels/j gratuits)
                  ATTENTION : clé différente de la clé /weather gratuite standard si
                  l'utilisateur n'a pas activé le plan One Call by Call.
    """
    key = _get_api_key(api_key)

    # On envoie le timestamp du début du jour demandé (midi UTC pour éviter
    # les ambiguïtés de changement de jour selon les fuseaux)
    dt_utc = int(date.replace(hour=12, minute=0, second=0, microsecond=0,
                               tzinfo=timezone.utc).timestamp())
    params = {
        "lat":   PARIS_LAT,
        "lon":   PARIS_LON,
        "dt":    dt_utc,
        "appid": key,
        "units": "metric",
    }

    try:
        response = requests.get(
            ONECALL_TIMEMACHINE_ENDPOINT, params=params, timeout=15
        )
    except requests.RequestException as exc:
        raise RuntimeError(
            f"Erreur connexion One Call timemachine ({date.date()}) : {exc}"
        ) from exc

    if response.status_code == 401:
        raise RuntimeError(
            "Erreur 401 timemachine : clé invalide ou plan One Call by Call "
            "non activé sur ce compte OWM."
        )
    if not response.ok:
        raise RuntimeError(
            f"Erreur One Call timemachine HTTP {response.status_code} "
            f"({date.date()}) : {response.text}"
        )

    data = response.json()
    rows = []
    try:
        # L'API retourne une liste 'data' avec une entrée par heure du jour
        for entry in data.get("data", []):
            ts       = entry["dt"]
            felt     = float(entry["feels_like"])   # directement fourni, pas de calcul
            humidity = entry["humidity"]
            wind_ms  = float(entry["wind_speed"])
            wind_kmh = wind_ms * 3.6
            interval = pd.to_datetime(ts, unit="s").round("h")
            rows.append({
                "interval": interval,
                "temp":     felt,
                "humidity": humidity,
                "wind_kmh": wind_kmh,
            })
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(
            f"Réponse inattendue One Call timemachine ({date.date()})."
        ) from exc

    if not rows:
        logger.warning("Aucune donnée historique retournée pour %s.", date.date())
        return pd.DataFrame(columns=["interval", "temp", "humidity", "wind_kmh"])

    df = pd.DataFrame(rows)
    df["humidity"] = df["humidity"].astype(pd.Int32Dtype())
    logger.debug(
        "Historique récupéré pour %s : %d créneaux.", date.date(), len(df)
    )
    return df


def fetch_paris_historical_range(
    debut: datetime,
    fin: datetime,
    api_key: Optional[str] = None,
) -> pd.DataFrame:
    """
    Récupère l'historique météo horaire sur une plage de dates (appel par jour).
    Maximum recommandé : 5 jours (limite pratique OWM pour données récentes fiables).
    Coût : 1 appel API par jour demandé.

    Paramètres :
        debut   : premier jour à récupérer (inclusif)
        fin     : dernier jour à récupérer (inclusif)
        api_key : clé One Call API 3.0
    """
    # Génération de la liste des jours à requêter (on exclut le jour courant
    # car /timemachine ne couvre pas les données futures)
    maintenant = datetime.now(tz=timezone.utc).replace(tzinfo=None)
    jours = pd.date_range(
        start=debut.replace(hour=0, minute=0, second=0, microsecond=0),
        end=min(fin, maintenant).replace(hour=0, minute=0, second=0, microsecond=0),
        freq="D",
    )

    if len(jours) == 0:
        logger.info("Aucun jour historique à récupérer (plage dans le futur).")
        return pd.DataFrame(columns=["interval", "temp", "humidity", "wind_kmh"])

    logger.info(
        "Récupération historique : %d jour(s) du %s au %s.",
        len(jours), jours[0].date(), jours[-1].date()
    )

    frames = []
    for jour in jours:
        try:
            df_jour = fetch_paris_historical(jour.to_pydatetime(), api_key=api_key)
            frames.append(df_jour)
        except RuntimeError as exc:
            # On logue l'erreur mais on continue sur les autres jours
            logger.error("Impossible de récupérer l'historique pour %s : %s", jour.date(), exc)

    if not frames:
        logger.warning("Aucun historique récupéré sur la plage demandée.")
        return pd.DataFrame(columns=["interval", "temp", "humidity", "wind_kmh"])

    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(subset=["interval"]).sort_values("interval").reset_index(drop=True)
    logger.info("Historique consolidé : %d créneaux horaires.", len(df))
    return df

# ─── Récupération prévisions météo (pas 3h → interpolation horaire) ───────────

def fetch_paris_forecast(api_key: Optional[str] = None) -> pd.DataFrame:
    """
    Récupère les prévisions météo Paris sur 5 jours (pas 3h, endpoint /forecast).
    Applique une interpolation linéaire pour obtenir un pas horaire.
    Retourne un DataFrame avec :
      - interval  : datetime heure pleine (UTC)
      - temp      : température ressentie interpolée (°C)
      - humidity  : humidité interpolée (Int32)
      - wind_kmh  : vent interpolé (km/h)
    """
    key = _get_api_key(api_key)
    params = {"q": "Paris,FR", "appid": key, "units": "metric", "lang": "fr"}

    try:
        response = requests.get(OPENWEATHER_FORECAST_ENDPOINT, params=params, timeout=15)
    except requests.RequestException as exc:
        raise RuntimeError(f"Erreur connexion OpenWeatherMap (forecast) : {exc}") from exc

    if response.status_code == 401:
        raise RuntimeError("Erreur 401 : clé API invalide (forecast).")
    if not response.ok:
        raise RuntimeError(
            f"Erreur OpenWeatherMap forecast (HTTP {response.status_code}) : {response.text}"
        )

    data = response.json()
    rows = []
    try:
        for entry in data["list"]:
            T        = float(entry["main"]["temp"])
            wind_ms  = float(entry["wind"]["speed"])
            humidity = float(entry["main"]["humidity"])   # float pour interpolation
            ts       = entry["dt"]
            wind_kmh = wind_ms * 3.6
            felt_temp = _compute_felt_temperature(T, wind_kmh)
            interval  = pd.to_datetime(ts, unit="s").round("h")
            rows.append({
                "interval": interval,
                "temp":     felt_temp,
                "humidity": humidity,
                "wind_kmh": wind_kmh,
            })
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError("Réponse inattendue de l'API OpenWeatherMap (forecast).") from exc

    if not rows:
        logger.warning("Aucune prévision retournée par l'API forecast.")
        return pd.DataFrame(columns=["interval", "temp", "humidity", "wind_kmh"])

    df = pd.DataFrame(rows).set_index("interval").sort_index()

    # ── Interpolation linéaire : pas 3h → pas 1h ──────────────────────────
    # On ré-indexe sur une grille horaire complète puis on interpole
    grille_horaire = pd.date_range(
        start=df.index.min(),
        end=df.index.max(),
        freq="h"
    )
    df = df.reindex(grille_horaire).interpolate(method="linear")
    df.index.name = "interval"
    df = df.reset_index()

    # Reconversion humidity en Int32 après interpolation
    df["humidity"] = df["humidity"].round().astype(pd.Int32Dtype())

    logger.debug("Forecast interpolé : %d créneaux horaires.", len(df))
    return df


# ─── Fonction principale ───────────────────────────────────────────────────────

def update_context_df(api_key: Optional[str] = None) -> None:
    """
    Met à jour context_df.parquet en trois étapes :

      1. MISE À JOUR des lignes Record=False avec les relevés/prévisions OWM.
      2. RATTRAPAGE du retard : couvre tous les créneaux depuis le premier
         Record=False (jusqu'à 5 jours de retard max supporté par l'API OWM).
      3. EXTENSION jusqu'à J+1 23h00 : ajoute les créneaux manquants
         (special_day=0, holiday=0, Record=False).

    Paramètre :
        api_key : Clé API OpenWeatherMap (optionnel).
                  Si absent → variable d'env OPENWEATHER_API_KEY.
                  Usage Airflow recommandé :
                      update_context_df(api_key=Variable.get("openweather_api_key"))

    Écriture atomique via fichier temporaire + rename POSIX.
    """
    logger.info("=== Début update_context_df ===")

    # ── 1. Chargement du context_df existant ──────────────────────────────────
    if not CONTEXT_DF_PATH.exists():
        raise FileNotFoundError(f"Fichier context_df introuvable : {CONTEXT_DF_PATH}")

    try:
        context_df = pd.read_parquet(CONTEXT_DF_PATH)
        logger.info("context_df chargé : %d lignes.", len(context_df))
        display(context_df.tail(2))
    except Exception as exc:
        raise RuntimeError(f"Impossible de lire {CONTEXT_DF_PATH} : {exc}") from exc

    # ── 2. Validation du schéma ───────────────────────────────────────────────
    colonnes_requises = {"interval", "temp", "humidity", "special_day", "holiday", "Record"}
    if not colonnes_requises.issubset(context_df.columns):
        manquantes = colonnes_requises - set(context_df.columns)
        raise ValueError(f"Colonnes manquantes dans context_df : {manquantes}")

    # Assure que 'interval' est bien en datetime (sans timezone)
    context_df["interval"] = pd.to_datetime(context_df["interval"]).dt.tz_localize(None)

    # ── 3. Séparation définitifs / à mettre à jour ────────────────────────────
    mask_record   = context_df["Record"].astype(bool)
    df_definitif  = context_df[mask_record].copy()
    df_a_maj      = context_df[~mask_record].copy()

    logger.info(
        "Lignes Record=True (définitives) : %d | Record=False (à maj) : %d",
        len(df_definitif), len(df_a_maj)
    )
    print( "Lignes Record=True (définitives) : %d | Record=False (à maj) : %d",
        len(df_definitif), len(df_a_maj))
    
    # ── 4. Calcul de la plage cible ───────────────────────────────────────────
    # Début : premier créneau Record=False (ou maintenant si context_df vide de False)
    # Fin   : J+1 à 23h00 (couverture prévisions 24h)
    maintenant   = datetime.now(tz=timezone.utc).replace(tzinfo=None)
    fin_cible    = (maintenant + timedelta(days=1)).replace(hour=23, minute=0, second=0, microsecond=0)

    # La grille doit couvrir TOUT context_df existant (depuis le min absolu)
    # pour ne créer aucun trou, pas seulement depuis le premier Record=False
    if context_df.empty:
        debut_cible = maintenant.replace(minute=0, second=0, microsecond=0)
        logger.info("context_df vide. Grille depuis maintenant jusqu'à %s.", fin_cible)
    else:
        debut_cible = context_df["interval"].min()
        logger.info(
            "Grille depuis le min absolu de context_df : %s | Fin cible : %s",
            debut_cible, fin_cible
        )
        print("Grille depuis le min absolu de context_df : %s | Fin cible : %s", debut_cible, fin_cible)

    # Grille horaire complète que context_df doit couvrir après mise à jour
    grille_cible = pd.date_range(start=debut_cible, end=fin_cible, freq="h")
    logger.info("Grille cible : %d créneaux horaires à couvrir.", len(grille_cible))
    print("Grille cible : %d créneaux horaires à couvrir.", len(grille_cible))
    
   # ── 5. Récupération des données météo ─────────────────────────────────────
    # Stratégie par source selon la nature du créneau :
    #   - Passé (> heure courante)  → One Call /timemachine (relevés réels, horaires natifs)
    #   - Heure courante            → /weather (relevé station temps réel)
    #   - Futur                     → /forecast (prévisions modèle, pas 3h → interpolation)

    maintenant_h = pd.Timestamp(maintenant).floor("h")
    premier_false = df_a_maj["interval"].min() if not df_a_maj.empty else maintenant_h

    # ── Historique via One Call /timemachine ──────────────────────────────────
    if premier_false < maintenant_h:
        logger.info(
            "Rattrapage historique nécessaire : %s → %s.",
            premier_false.date(), maintenant_h.date()
        )
        try:
            df_historical = fetch_paris_historical_range(
                debut=premier_false.to_pydatetime(),
                fin=maintenant.replace(hour=0, minute=0, second=0, microsecond=0),
                api_key=api_key,
            )
            df_historical["interval"] = pd.to_datetime(
                df_historical["interval"]
            ).dt.tz_localize(None)
            logger.info("Historique récupéré : %d créneaux.", len(df_historical))
        except RuntimeError as exc:
            logger.error("Échec historique One Call : %s — ignoré.", exc)
            df_historical = pd.DataFrame(columns=["interval", "temp", "humidity", "wind_kmh"])
    else:
        df_historical = pd.DataFrame(columns=["interval", "temp", "humidity", "wind_kmh"])

    # ── Relevé courant (/weather) ─────────────────────────────────────────────
    logger.info("Récupération météo actuelle...")
    try:
        df_current = fetch_paris_weather(api_key=api_key)
        df_current["interval"] = pd.to_datetime(df_current["interval"]).dt.tz_localize(None)
        logger.info("Météo actuelle : %s", df_current["interval"].iloc[0])
    except RuntimeError as exc:
        logger.error("Échec météo actuelle : %s — ignoré.", exc)
        df_current = pd.DataFrame(columns=["interval", "temp", "humidity", "wind_kmh"])

    # ── Prévisions futures (/forecast) ────────────────────────────────────────
    logger.info("Récupération des prévisions (5 jours)...")
    try:
        df_forecast = fetch_paris_forecast(api_key=api_key)
        df_forecast["interval"] = pd.to_datetime(df_forecast["interval"]).dt.tz_localize(None)
        logger.info("Prévisions récupérées : %d créneaux.", len(df_forecast))
    except RuntimeError as exc:
        logger.error("Échec prévisions : %s — ignoré.", exc)
        df_forecast = pd.DataFrame(columns=["interval", "temp", "humidity", "wind_kmh"])

    # ── Fusion : historique → current → forecast (priorité décroissante) ─────
    # L'ordre du concat détermine la priorité lors du drop_duplicates keep="first"
    df_meteo = (
        pd.concat([df_historical, df_current, df_forecast], ignore_index=True)
        .drop_duplicates(subset=["interval"], keep="first")
        .set_index("interval")
        .sort_index()
    )

    # ── 6. Table météo unifiée (current prioritaire sur forecast) ─────────────
    df_meteo = (
        pd.concat([df_current, df_forecast], ignore_index=True)
        .drop_duplicates(subset=["interval"], keep="first")
        .set_index("interval")
        .sort_index()
    )
    display(df_meteo)
    if df_meteo.empty:
        logger.error(
            "Aucune donnée météo disponible (current + forecast vides). "
            "context_df non modifié."
        )
        return

    # ── 7. Construction du DataFrame final sur la grille cible ────────────────
    # On part des lignes définitives et on reconstruit toutes les heures cibles.
    colonnes_finales = list(context_df.columns)

    # DataFrame squelette sur la grille cible
    df_grille = pd.DataFrame({"interval": grille_cible})

    # Merge avec les données météo (left join → NaN si créneau hors couverture API)
    df_grille = df_grille.merge(
        df_meteo[["temp", "humidity"]].reset_index(),
        on="interval",
        how="left"
    )

    # Récupération des colonnes non-météo depuis context_df existant
    # (special_day, holiday éventuellement déjà renseignés)
    cols_contexte = ["interval", "special_day", "holiday", "Record"]
    cols_contexte_dispo = [c for c in cols_contexte if c in context_df.columns]
    df_contexte_existant = context_df[cols_contexte_dispo].copy()
    df_contexte_existant["interval"] = pd.to_datetime(
        df_contexte_existant["interval"]
    ).dt.tz_localize(None)

    df_grille = df_grille.merge(df_contexte_existant, on="interval", how="left")

    # Valeurs par défaut pour les nouveaux créneaux (extension J+1)
    df_grille["special_day"] = df_grille["special_day"].fillna(0).astype(int)
    df_grille["holiday"]     = df_grille["holiday"].fillna(0).astype(int)
    df_grille["Record"]      = df_grille["Record"].fillna(False).astype(bool)

    # Typage final
    df_grille["humidity"] = df_grille["humidity"].astype(pd.Int32Dtype())
    display(df_grille)
    
    # Lignes sans couverture météo : on conserve les valeurs existantes si disponibles
    lignes_sans_meteo = df_grille["temp"].isna().sum()
    if lignes_sans_meteo > 0:
        logger.warning(
            "%d créneau(x) sans couverture API météo — valeurs existantes conservées si dispo.",
            lignes_sans_meteo
        )
        # Remplissage depuis context_df d'origine pour ces créneaux
        df_orig_meteo = context_df[["interval", "temp", "humidity"]].copy()
        df_orig_meteo["interval"] = pd.to_datetime(
            df_orig_meteo["interval"]
        ).dt.tz_localize(None)
        df_grille = df_grille.merge(
            df_orig_meteo.rename(columns={"temp": "temp_orig", "humidity": "humidity_orig"}),
            on="interval",
            how="left"
        )
        masque_vide = df_grille["temp"].isna()
        df_grille.loc[masque_vide, "temp"]     = df_grille.loc[masque_vide, "temp_orig"]
        df_grille.loc[masque_vide, "humidity"] = df_grille.loc[masque_vide, "humidity_orig"]
        df_grille.drop(columns=["temp_orig", "humidity_orig"], inplace=True)

    # ── Détection et bouchage des NaN résiduels ───────────────────────────────
    # SARIMAX ne tolère pas les NaN sur les variables exogènes.
    # On interpole linéairement les trous résiduels en laissant Record=False
    # pour qu'ils soient candidats à une mise à jour réelle lors du prochain appel.
    for col in ["temp", "humidity"]:
        nb_nan = df_grille[col].isna().sum()
        if nb_nan > 0:
            intervals_nan = df_grille.loc[df_grille[col].isna(), "interval"].tolist()
            logger.warning(
                "Colonne '%s' : %d NaN détecté(s) aux créneaux suivants → "
                "interpolation linéaire appliquée (Record=False conservé) : %s",
                col, nb_nan, intervals_nan
            )

    # Interpolation sur les colonnes numériques (nécessite un index ordonné)
    df_grille = df_grille.sort_values("interval").reset_index(drop=True)
    df_grille["temp"] = df_grille["temp"].interpolate(method="linear")
    df_grille["humidity"] = (
        df_grille["humidity"]
        .astype(float)               # interpolate ne fonctionne pas sur Int32 nullable
        .interpolate(method="linear")
        .round()
        .astype(pd.Int32Dtype())
    )

    # NaN en tête ou en queue (hors plage interpolable) → forward/backfill de dernier recours
    nb_nan_residuels = df_grille["temp"].isna().sum() + df_grille["humidity"].isna().sum()
    if nb_nan_residuels > 0:
        logger.warning(
            "%d NaN non interpolables (bords de plage) → ffill/bfill appliqué.",
            nb_nan_residuels
        )
        df_grille["temp"]     = df_grille["temp"].ffill().bfill()
        df_grille["humidity"] = df_grille["humidity"].ffill().bfill()    

    # ── Marquage Record=True ──────────────────────────────────────────────────
    # Sources considérées comme relevés réels (non prévisions) :
    #   - /weather (heure courante)
    #   - /timemachine One Call (historique horaire mesuré)
    # /forecast reste Record=False (sortie de modèle numérique)
    intervals_releves = set()
    if not df_current.empty:
        intervals_releves.update(df_current["interval"])
    if not df_historical.empty:
        intervals_releves.update(df_historical["interval"])

    if intervals_releves:
        masque_releve = df_grille["interval"].isin(intervals_releves)
        nb_nouveaux   = masque_releve.sum() - df_grille.loc[masque_releve, "Record"].sum()
        df_grille.loc[masque_releve, "Record"] = True
        logger.info(
            "Créneaux passés à Record=True : %d (%d /timemachine + %d /weather, "
            "dont %d nouvellement consolidés).",
            masque_releve.sum(),
            len(df_historical),
            len(df_current),
            int(nb_nouveaux),
        )

    # ── 8. Reconstruction finale : définitifs + grille mise à jour ────────────
    
    # ── Dédoublonnage défensif sur interval ───────────────────────────────────
    # En cas de doublon (chevauchement current/forecast ou exécutions concurrentes),
    # on conserve la ligne Record=True si elle existe, sinon la première occurrence.
    df_grille = (
        df_grille
        .sort_values(["interval", "Record"], ascending=[True, False])  # True avant False
        .drop_duplicates(subset=["interval"], keep="first")
        .reset_index(drop=True)
    )
    
    df_final = (
        pd.concat([df_definitif, df_grille[colonnes_finales]], ignore_index=True)
        .sort_values(["interval", "Record"], ascending=[True, False])  # True avant False
        .drop_duplicates(subset=["interval"], keep="first")
        .sort_values("interval")
        .reset_index(drop=True)
    )
    display(df_final)
    nb_total   = len(df_final)
    nb_nouveaux = len(df_grille) - len(df_a_maj) if not df_a_maj.empty else len(df_grille)
    logger.info(
        "DataFrame final : %d lignes | ~%d nouveaux créneaux ajoutés.",
        nb_total, max(nb_nouveaux, 0)
    )

    # ── 9. Vérification d'intégrité finale ───────────────────────────────────────
    # Contrôle qu'il n'y a ni trou horaire ni NaN dans le DataFrame final
    intervals_finaux = pd.DatetimeIndex(df_final["interval"].sort_values())
    diffs = intervals_finaux.to_series().diff().dropna()
    trous = diffs[diffs > pd.Timedelta("1h")]
    if not trous.empty:
        logger.error(
            "INTÉGRITÉ : %d trou(s) horaire(s) détecté(s) dans df_final : %s",
            len(trous), trous.index.tolist()
        )
    else:
        logger.info("Intégrité OK : aucun trou horaire dans df_final.")

    for col in ["temp", "humidity"]:
        nb_nan_final = df_final[col].isna().sum()
        if nb_nan_final > 0:
            logger.error(
                "INTÉGRITÉ : %d NaN résiduels dans la colonne '%s' après reconstruction.",
                nb_nan_final, col
            )
        else:
            logger.info("Intégrité OK : colonne '%s' sans NaN.", col)
    
    # ── 10. Écriture atomique ────────────────────────────────────────────────── 
    repertoire = CONTEXT_DF_PATH.parent
    chemin_tmp: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=repertoire,
            suffix=".parquet.tmp",
            delete=False
        ) as f_tmp:
            chemin_tmp = Path(f_tmp.name)

        df_final.to_parquet(chemin_tmp, index=False)
        shutil.move(str(chemin_tmp), str(CONTEXT_DF_PATH))
        logger.info("Écriture atomique réussie → %s", CONTEXT_DF_PATH)

    except Exception as exc:
        if chemin_tmp and chemin_tmp.exists():
            chemin_tmp.unlink()
            logger.debug("Fichier temporaire supprimé : %s", chemin_tmp)
        raise RuntimeError(f"Échec écriture atomique context_df : {exc}") from exc

    logger.info("=== Fin update_context_df ===")

    




