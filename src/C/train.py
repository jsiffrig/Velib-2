import os
import logging
import numpy as np
import pandas as pd
import json
import pickle
from datetime import datetime, timedelta
from statsmodels.tsa.statespace.sarimax import SARIMAX

logger = logging.getLogger(__name__)

def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ajoute les features dérivées et passe interval en index.
    Encodage circulaire de l'heure + flag week-end.
    """
    df = df.copy()
    
    # Encodage circulaire de l'heure (24h → cercle trigonométrique)
    df["h_sin"] = np.sin(2 * np.pi * df["interval"].dt.hour / 24)
    df["h_cos"] = np.cos(2 * np.pi * df["interval"].dt.hour / 24)
    
    # Flag week-end : samedi=6, dimanche=7 (weekday = dt.weekday + 1)
    df["is_WE"] = (df["weekday"].isin([6, 7])).astype("int8")
    
    # Interval en index
    df = df.set_index("interval")
    
    return df


def train_sarimax(
    X_df: pd.DataFrame,
    y_variable: str,
    station_id: int,
    models_path: str = "models",
    sarimax_params: dict = None
) -> tuple[object, dict]:
    """
    Prépare les features, entraîne un modèle SARIMAX et évalue ses performances.
    
    Paramètres :
        X_df         : DataFrame issu de prepare_X_for_train (index temporel ou colonne interval)
        y_variable   : 'mecha' ou 'ebike'
        station_id   : identifiant de la station
        models_path  : répertoire racine pour sauvegarder modèles et logs
        sarimax_params : paramètres SARIMAX optionnels (surcharge les défauts)
    
    Retourne :
        model  : modèle SARIMAX fitté
        log    : dictionnaire de performances et métadonnées
    """
    log = {"station_id": station_id, "y_variable": y_variable, "status": "error", "étapes": {}}

    # -------------------------------------------------------------------------
    # Validation de y_variable
    # -------------------------------------------------------------------------
    if y_variable not in ("mecha", "ebike"):
        msg = f"y_variable doit être 'mecha' ou 'ebike', reçu : '{y_variable}'"
        logger.error(f"[Station {station_id}] {msg}")
        log["message"] = msg
        return None, log

    y_col    = f"{y_variable}_mean"
    sm_col   = f"{y_variable}_mean_SM"
    x_cols   = ["temp", "humidity", "holiday", "special_day", "h_sin", "h_cos", "is_WE", sm_col, "is_OK"]

    # -------------------------------------------------------------------------
    # 1. Préparation des features
    # -------------------------------------------------------------------------
    try:
        # Réinitialise l'index si interval est déjà en index
        if X_df.index.name == "interval":
            df = X_df.reset_index()
        else:
            df = X_df.copy()

        df["interval"] = pd.to_datetime(df["interval"])
        df = df.sort_values("interval").reset_index(drop=True)
        df = prepare_features(df)  # ajoute h_sin, h_cos, is_WE et passe interval en index

        logger.info(f"[Station {station_id}] Features préparées : {len(df)} lignes")
        log["étapes"]["features"] = {"lignes": len(df), "colonnes": list(df.columns)}
    except Exception as e:
        msg = f"Erreur préparation features : {e}"
        logger.error(f"[Station {station_id}] {msg}")
        log["message"] = msg
        return None, log

    # -------------------------------------------------------------------------
    # 2. Vérification des colonnes requises
    # -------------------------------------------------------------------------
    cols_manquantes = [c for c in [y_col] + x_cols if c not in df.columns]
    if cols_manquantes:
        msg = f"Colonnes manquantes : {cols_manquantes}"
        logger.error(f"[Station {station_id}] {msg}")
        log["message"] = msg
        return None, log

    # -------------------------------------------------------------------------
    # 3. Train / Test split temporel — dernières 48h en test
    # -------------------------------------------------------------------------
    try:
        split_date = df.index.max() - timedelta(hours=48)
        df_train   = df[df.index <= split_date].copy()
        df_test    = df[df.index >  split_date].copy()

        logger.info(
            f"[Station {station_id}] Split : train={len(df_train)} lignes "
            f"({df_train.index.min()} → {df_train.index.max()}), "
            f"test={len(df_test)} lignes ({df_test.index.min()} → {df_test.index.max()})"
        )
        log["étapes"]["split"] = {
            "split_date": str(split_date),
            "n_train": len(df_train),
            "n_test": len(df_test)
        }
    except Exception as e:
        msg = f"Erreur split train/test : {e}"
        logger.error(f"[Station {station_id}] {msg}")
        log["message"] = msg
        return None, log

    # -------------------------------------------------------------------------
    # 4. Extraction Y et X
    # -------------------------------------------------------------------------
    y_train = df_train[y_col]
    y_test  = df_test[y_col]
    X_train = df_train[x_cols].astype(float)
    X_test  = df_test[x_cols].astype(float)

    # -------------------------------------------------------------------------
    # 5. Fit du modèle SARIMAX
    # -------------------------------------------------------------------------
    default_params = {
        "order": (1, 0, 0),
        "seasonal_order": (1, 0, 0, 6),   # saisonnalité 1h
        "enforce_stationarity": False,
        "enforce_invertibility": False,
        "missing": "drop"
    }
    merged_params = {**default_params, **(sarimax_params or {})}
    print("Sarimax training")
    print("params", merged_params)
    display(X_train)
    try:
        sarimax_model = SARIMAX(
            endog=y_train,
            exog=X_train,
            order=merged_params["order"],
            seasonal_order=merged_params["seasonal_order"],
            enforce_stationarity=merged_params["enforce_stationarity"],
            enforce_invertibility=merged_params["enforce_invertibility"],
            missing=merged_params["missing"]
        )

        try:
            model = sarimax_model.fit(disp=True)
            logger.info(f"[Station {station_id}] Fit SARIMAX OK (L-BFGS)")
            log["étapes"]["fit"] = {"méthode": "L-BFGS"}
        except Exception:
            logger.warning(f"[Station {station_id}] L-BFGS échoué, fallback Powell")
            print(f"[Station {station_id}] L-BFGS échoué, fallback Powell")
            model = sarimax_model.fit(method="powell", disp=False)
            log["étapes"]["fit"] = {"méthode": "powell (fallback)"}

    except Exception as e:
        msg = f"Erreur fit SARIMAX : {e}"
        logger.error(f"[Station {station_id}] {msg}")
        log["message"] = msg
        return None, log

    print("Sarimax trained")
    # -------------------------------------------------------------------------
    # 6. Évaluation par horizon de prédiction
    #    On tire aléatoirement des points de départ sur train (20) et test (5)
    #    Condition : pas de NaN sur les 24h précédentes ET les 24h suivantes
    #    Horizons : de 10min (1 pas) à 24h (144 pas)
    # -------------------------------------------------------------------------
    horizons_pas   = list(range(1, 145))          # 1 à 144 pas de 10min
    horizons_label = [f"{h*10}min" for h in horizons_pas]
    
    # Nombre de pas pour 24h (fenêtre de validation autour du point de départ)
    PAS_24H = 144

    def points_valides(df_subset: pd.DataFrame, n_points: int, seed: int = 42) -> list:
        """
        Sélectionne n_points indices de départ valides :
        pas de NaN sur les 24h précédentes ni les 24h suivantes.
        """
        rng      = np.random.default_rng(seed)
        indices  = df_subset.index.tolist()
        candidats = []

        for i in range(PAS_24H, len(indices) - PAS_24H):
            fenetre = df_subset.iloc[i - PAS_24H : i + PAS_24H][[y_col] + x_cols]
            if not fenetre.isna().any().any():
                candidats.append(i)

        if len(candidats) == 0:
            return []

        choix = rng.choice(candidats, size=min(n_points, len(candidats)), replace=False)
        return sorted(choix.tolist())

    def mae_par_horizon(df_full: pd.DataFrame, points_depart: list) -> dict:
        """
        Calcule la MAE pour chaque horizon (1 à 144 pas) en moyennant sur les points de départ.
        Utilise apply_func avec les exog futures pour chaque fenêtre.
        """
        # Accumulation des erreurs absolues par horizon
        erreurs = {h: [] for h in horizons_pas}

        for idx in points_depart:
            start_pos = df_full.index[idx]

            # Prédiction sur 144 pas depuis ce point
            try:
                exog_future = df_full[x_cols].iloc[idx : idx + PAS_24H].astype(float)
                pred = model.get_prediction(
                    start=start_pos,
                    end=df_full.index[idx + PAS_24H - 1],
                    exog=exog_future
                ).predicted_mean

                y_reel = df_full[y_col].iloc[idx : idx + PAS_24H]

                for h in horizons_pas:
                    if h <= len(pred) and h <= len(y_reel):
                        erreurs[h].append(abs(pred.iloc[h - 1] - y_reel.iloc[h - 1]))
            except Exception as e:
                logger.warning(f"[Station {station_id}] Prédiction échouée au point {start_pos} : {e}")
                continue

        # MAE moyenne par horizon
        return {
            horizons_label[h - 1]: round(float(np.mean(v)), 4) if v else None
            for h, v in erreurs.items()
        }

    try:
        # Points de départ sur train et test
        print("test train")
        pts_train = points_valides(df_train, n_points=20, seed=42)
        print("test test")
        pts_test  = points_valides(df_test,  n_points=5,  seed=42)

        logger.info(f"[Station {station_id}] Points évaluation : {len(pts_train)} train, {len(pts_test)} test")

        mae_train = mae_par_horizon(df_train, pts_train)
        mae_test  = mae_par_horizon(df_test,  pts_test)

        # Résumé synthétique : MAE à 30min, 1h, 6h, 12h, 24h
        horizons_cles = {"30min": 3, "1h": 6, "6h": 36, "12h": 72, "24h": 144}
        résumé_train  = {label: mae_train.get(f"{pas*10}min") for label, pas in horizons_cles.items()}
        résumé_test   = {label: mae_test.get(f"{pas*10}min")  for label, pas in horizons_cles.items()}

        logger.info(f"[Station {station_id}] MAE test résumé : {résumé_test}")
        log["étapes"]["évaluation"] = {
            "n_points_train": len(pts_train),
            "n_points_test":  len(pts_test),
            "MAE_train_résumé": résumé_train,
            "MAE_test_résumé":  résumé_test,
            "MAE_train_detail": mae_train,
            "MAE_test_detail":  mae_test
        }
    except Exception as e:
        msg = f"Erreur évaluation : {e}"
        logger.error(f"[Station {station_id}] {msg}")
        log["étapes"]["évaluation"] = {"erreur": msg}

    # -------------------------------------------------------------------------
    # 7. Sauvegarde du modèle
    # -------------------------------------------------------------------------
    try:
        date_str   = datetime.now().strftime("%Y_%m_%d")
        model_dir  = os.path.join(models_path, "sarimax", f"model_{station_id}_{y_variable}_{date_str}")
        os.makedirs(model_dir, exist_ok=True)
        model_file = os.path.join(model_dir, "model.pkl")

        with open(model_file, "wb") as f:
            pickle.dump(model, f)

        logger.info(f"[Station {station_id}] Modèle sauvegardé : {model_file}")
        log["étapes"]["sauvegarde_modèle"] = {"chemin": model_file}
    except Exception as e:
        msg = f"Erreur sauvegarde modèle : {e}"
        logger.warning(f"[Station {station_id}] {msg}")
        log["étapes"]["sauvegarde_modèle"] = {"erreur": msg}

    # -------------------------------------------------------------------------
    # 8. Sauvegarde des logs de performance
    # -------------------------------------------------------------------------
    try:
        log_dir  = os.path.join(models_path, "logs")
        os.makedirs(log_dir, exist_ok=True)
        log_file = os.path.join(log_dir, f"log_{station_id}_{y_variable}_{date_str}.json")

        log["status"]         = "success"
        log["date_entrainement"] = date_str
        log["params_sarimax"] = merged_params

        with open(log_file, "w", encoding="utf-8") as f:
            json.dump(log, f, ensure_ascii=False, indent=2)

        logger.info(f"[Station {station_id}] Log sauvegardé : {log_file}")
    except Exception as e:
        logger.warning(f"[Station {station_id}] Erreur sauvegarde log : {e}")

    return model, log