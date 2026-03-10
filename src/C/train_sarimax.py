import os
import logging
import numpy as np
import pandas as pd
import json
import pickle
from datetime import datetime, timedelta
from statsmodels.tsa.statespace.sarimax import SARIMAX
import time
import warnings
warnings.filterwarnings("ignore")

logger = logging.getLogger(__name__)








def prepare_X_for_train(
    station_id: int,
    SM_df: pd.DataFrame,
    context_df: pd.DataFrame,
    data_path: str = "data/history"
) -> tuple[pd.DataFrame, dict]:
    """
    Prépare le DataFrame d'entraînement pour une station donnée.
    
    Étapes :
        1. Chargement de l'historique station depuis data/history/
        2. Merge avec context_df pour la météo et les flags calendaires
        3. Ajout de hour et weekday
        4. Interpolation linéaire pour combler les gaps (df 10min / context 1h)
        5. Merge avec SM_df pour les moyennes saisonnières
        6. Vérification de la complétude de la grille
    
    Retourne :
        df      : DataFrame prêt pour l'entraînement
        log     : Dictionnaire de logs et métriques
    """
    log = {
        "station_id": station_id,
        "status": "error",
        "étapes": {}
    }

    # ------------------------------------------------------------------
    # 1. Chargement du fichier historique de la station
    # ------------------------------------------------------------------
    file_path = os.path.join(data_path, f"station_{int(station_id)}.parquet")
    
    if not os.path.exists(file_path):
        msg = f"Fichier introuvable : {file_path}"
        logger.error(f"[Station {station_id}] {msg}")
        log["message"] = msg
        return pd.DataFrame(), log

    try:
        df = pd.read_parquet(file_path)
        n_raw = len(df)
        logger.info(f"[Station {station_id}] Fichier chargé : {n_raw} lignes")
        log["étapes"]["chargement"] = {"lignes_brutes": n_raw}
    except Exception as e:
        msg = f"Erreur lecture parquet : {e}"
        logger.error(f"[Station {station_id}] {msg}")
        log["message"] = msg
        return pd.DataFrame(), log

    # Vérification colonne interval
    if "interval" not in df.columns:
        msg = "Colonne 'interval' absente du fichier station"
        logger.error(f"[Station {station_id}] {msg}")
        log["message"] = msg
        return pd.DataFrame(), log

    # Forcer le type datetime
    df["interval"] = pd.to_datetime(df["interval"])
    df = df.sort_values("interval").reset_index(drop=True)

    # ------------------------------------------------------------------
    # 2. Merge avec context_df : météo + flags calendaires
    #    context_df est horaire → chaque heure matche les 6 lignes 10min
    #    les minutes non-heure-pile auront NaN → interpolées à l'étape 4
    # ------------------------------------------------------------------
    cols_context = ["interval", "temp", "humidity", "holiday", "special_day"]
    
    cols_manquantes = [c for c in cols_context if c not in context_df.columns]
    if cols_manquantes:
        msg = f"Colonnes manquantes dans context_df : {cols_manquantes}"
        logger.error(f"[Station {station_id}] {msg}")
        log["message"] = msg
        return pd.DataFrame(), log
    
    try:
        ctx = context_df[cols_context].copy()
        ctx["interval"] = pd.to_datetime(ctx["interval"])
    
        df = df.merge(ctx, on="interval", how="left")
    
        nan_apres_merge = df[["temp", "humidity"]].isna().sum().to_dict()
        logger.info(f"[Station {station_id}] Merge context_df OK : {len(df)} lignes, NaN météo={nan_apres_merge}")
        log["étapes"]["merge_context"] = {"lignes": len(df), "NaN_avant_interpolation": nan_apres_merge}
    
    except Exception as e:
        msg = f"Erreur merge context_df : {e}"
        logger.error(f"[Station {station_id}] {msg}")
        log["message"] = msg
        return pd.DataFrame(), log

    # ------------------------------------------------------------------
    # 3. Ajout de hour, weekday et minute_fraction pour interpolation SM
    # ------------------------------------------------------------------
    df["hour"]    = df["interval"].dt.hour
    df["weekday"] = df["interval"].dt.weekday  # lundi=0 ... dimanche=6

    # Fraction de l'heure écoulée (0.0 à 1.0) pour interpolation SM
    # Ex : 10:20 → fraction = 20/60 = 0.333
    df["_minute_frac"] = df["interval"].dt.minute / 60.0

    # ------------------------------------------------------------------
    # 4. Interpolation linéaire météo
    #    Les lignes non-heure-pile ont NaN après le merge → interpolation
    # ------------------------------------------------------------------
    try:
        df["temp"]        = df["temp"].interpolate(method="linear", limit_direction="both")
        df["humidity"]    = df["humidity"].interpolate(method="linear", limit_direction="both")
        df["holiday"]     = df["holiday"].ffill().bfill().astype("int8")
        df["special_day"] = df["special_day"].ffill().bfill().astype("int8")

        nan_meteo = df[["temp", "humidity", "holiday", "special_day"]].isna().sum().to_dict()
        logger.info(f"[Station {station_id}] Interpolation météo OK, NaN={nan_meteo}")
        log["étapes"]["interpolation_meteo"] = {"NaN_résiduels": nan_meteo}

    except Exception as e:
        msg = f"Erreur interpolation météo : {e}"
        logger.error(f"[Station {station_id}] {msg}")
        log["message"] = msg
        return pd.DataFrame(), log

    # ------------------------------------------------------------------
    # 5. Merge avec SM_df à H (heure courante)
    #    Clés : station_id, hour, weekday, holiday, special_day
    # ------------------------------------------------------------------
    try:
        sm_station = SM_df[SM_df["station_id"] == station_id].copy()
        sm_cols    = [c for c in SM_df.columns if c.endswith("_SM")]

        if sm_station.empty:
            logger.warning(f"[Station {station_id}] SM_df vide pour cette station")
            log["étapes"]["merge_SM"] = {"statut": "ignoré — SM_df vide"}
            # On crée des colonnes SM à NaN pour ne pas bloquer la suite
            for col in sm_cols:
                df[col] = np.nan
        else:
            for col in ["hour", "weekday", "holiday", "special_day"]:
                df[col]           = df[col].astype("int64")
                sm_station[col]   = sm_station[col].astype("int64")

            # Merge H (heure courante) → colonnes _SM renommées _h0
            sm_h0 = sm_station.drop(columns=["station_id"]).rename(
                columns={col: f"{col}_h0" for col in sm_cols}
            )
            df = df.merge(sm_h0, on=["hour", "weekday", "holiday", "special_day"], how="left")

            # Merge H+1 (heure suivante) → colonnes _SM renommées _h1
            df["_hour_next"] = (df["hour"] + 1) % 24

            sm_h1 = sm_station.drop(columns=["station_id"]).rename(
                columns={col: f"{col}_h1" for col in sm_cols}
            )
            # Renommer 'hour' en '_hour_next' pour le merge H+1
            sm_h1 = sm_h1.rename(columns={"hour": "_hour_next"})

            df = df.merge(sm_h1, on=["_hour_next", "weekday", "holiday", "special_day"], how="left")

            # Interpolation linéaire entre H et H+1 :
            # SM(t) = SM_h0 + fraction * (SM_h1 - SM_h0)
            for col in sm_cols:
                h0   = df[f"{col}_h0"].values
                h1   = df[f"{col}_h1"].values
                frac = df["_minute_frac"].values

                interpolé        = h0 + frac * (h1 - h0)
                # Fallback si h1 manque : on garde h0
                mask_nan_h1      = np.isnan(h1)
                interpolé[mask_nan_h1] = h0[mask_nan_h1]
                df[col]          = interpolé

            # Nettoyage colonnes temporaires
            cols_tmp = (
                [f"{col}_h0" for col in sm_cols] +
                [f"{col}_h1" for col in sm_cols] +
                ["_hour_next", "_minute_frac"]
            )
            df = df.drop(columns=[c for c in cols_tmp if c in df.columns])

            nan_sm = {col: int(df[col].isna().sum()) for col in sm_cols}
            logger.info(f"[Station {station_id}] Interpolation SM OK, NaN={nan_sm}")
            log["étapes"]["merge_SM"] = {"statut": "ok", "NaN_SM": nan_sm}

    except Exception as e:
        msg = f"Erreur merge/interpolation SM : {e}"
        logger.error(f"[Station {station_id}] {msg}")
        log["message"] = msg
        return pd.DataFrame(), log
    
    # ------------------------------------------------------------------
    # 5. Vérification de complétude
    #    Les seules colonnes autorisées à avoir des NaN sont les cibles
    # ------------------------------------------------------------------
    cols_cibles_autorisees = {"mecha_mean", "mecha_last", "ebike_mean", "ebike_last"}
    
    nan_par_col = df.isna().sum()
    nan_par_col = nan_par_col[nan_par_col > 0]  # Seulement les colonnes avec NaN
    
    # Colonnes avec NaN non autorisées
    cols_nan_inattendus = {
        col: int(count)
        for col, count in nan_par_col.items()
        if col not in cols_cibles_autorisees
    }

    if cols_nan_inattendus:
        logger.warning(
            f"[Station {station_id}] NaN inattendus détectés dans : {cols_nan_inattendus}"
        )
    else:
        logger.info(f"[Station {station_id}] Grille complète — aucun NaN inattendu")

    # NaN dans les colonnes cibles (informatif)
    nan_cibles = {
        col: int(nan_par_col[col])
        for col in cols_cibles_autorisees
        if col in nan_par_col.index
    }

    log["étapes"]["validation"] = {
        "NaN_inattendus": cols_nan_inattendus,
        "NaN_colonnes_cibles": nan_cibles,
        "grille_complète": len(cols_nan_inattendus) == 0
    }

    # ------------------------------------------------------------------
    # Résumé final
    # ------------------------------------------------------------------
    log["status"]          = "success" if len(cols_nan_inattendus) == 0 else "warning"
    log["lignes_finales"]  = len(df)
    log["colonnes"]        = list(df.columns)

    logger.info(
        f"[Station {station_id}] prepare_X_for_train terminé — "
        f"{len(df)} lignes, statut={log['status']}"
    )

    return df, log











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
    sarimax_params: dict = None,
    n_eval: int = 30
) -> tuple[object, dict]:
    """
    Entraîne un modèle SARIMAX sur l'intégralité de X_df et évalue ses performances.

    Paramètres :
        X_df           : DataFrame issu de prepare_X_for_train
        y_variable     : 'mecha' ou 'ebike'
        station_id     : identifiant de la station
        models_path    : répertoire racine pour sauvegarder modèles et logs
        sarimax_params : paramètres SARIMAX optionnels (surcharge les défauts)
        n_eval         : nombre de points de départ pour l'évaluation (défaut 20)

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

    y_col  = f"{y_variable}_mean"
    sm_col = f"{y_variable}_mean_SM"
    x_cols = ["temp", "humidity", "holiday", "special_day", "h_sin", "h_cos", "is_WE", sm_col, "is_OK"]

    # -------------------------------------------------------------------------
    # 1. Préparation des features
    # -------------------------------------------------------------------------
    try:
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
    # 3. Extraction Y et X — entraînement sur la totalité des données
    # -------------------------------------------------------------------------
    y_train = df[y_col]
    X_train = df[x_cols].astype(float)

    logger.info(f"[Station {station_id}] Entraînement sur {len(df)} lignes")
    log["étapes"]["données"] = {"n_total": len(df)}

    # -------------------------------------------------------------------------
    # 4. Fit du modèle SARIMAX
    # -------------------------------------------------------------------------
    default_params = {
        "order": (1, 0, 0),
        "seasonal_order": (0, 0, 0, 0),    # saisonnalité horaire : 6 pas de 10min = 1h
        "trend": "c",               # ← force le terme constant explicite
        "enforce_stationarity": False,
        "enforce_invertibility": False,
        "missing": "drop"
    }
    merged_params = {**default_params, **(sarimax_params or {})}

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
            model = sarimax_model.fit(disp=False)
            logger.info(f"[Station {station_id}] Fit SARIMAX OK (L-BFGS)")
            log["étapes"]["fit"] = {"méthode": "L-BFGS", "params": merged_params}
        except Exception:
            logger.warning(f"[Station {station_id}] L-BFGS échoué, fallback Powell")
            model = sarimax_model.fit(method="powell", disp=False)
            log["étapes"]["fit"] = {"méthode": "powell (fallback)", "params": merged_params}

    except Exception as e:
        msg = f"Erreur fit SARIMAX : {e}"
        logger.error(f"[Station {station_id}] {msg}")
        log["message"] = msg
        return None, log
   
    # -------------------------------------------------------------------------
    # 5. Extraction des coefficients 
    # -------------------------------------------------------------------------
    try:
        coefs        = model.params.to_dict()
        coef_exog_eval  = {col: float(coefs[col]) for col in x_cols if col in coefs and pd.notna(coefs[col])}
        ar1_eval        = float(coefs.get("ar.L1", 0.0))
        intercept_eval  = float(coefs.get("const", 0.0))

        logger.info(
            f"[Station {station_id}] Coefficients extraits : "
            f"{len(coef_exog_eval)} exog, ar1={ar1_eval:.4f}, intercept={intercept_eval:.4f}"
        )
    except Exception as e:
        msg = f"Erreur extraction coefficients : {e}"
        logger.error(f"[Station {station_id}] {msg}")
        coef_exog_eval = {}
        ar1_eval       = 0.0
        intercept_eval = 0.0

    
    # -------------------------------------------------------------------------
    # 6. Sauvegarde des coefficients SARIMAX dans coef_df
    #     Colonnes : station_id | variable | un coef par paramètre estimé
    #     Fichier  : data/meta/coef_df.parquet
    # -------------------------------------------------------------------------
    try:
        nouvelle_ligne = {"station_id": station_id, "variable": y_variable}
        nouvelle_ligne.update(coefs)

        #coef_path = os.path.join("data", "meta", "coef_df.parquet")
        coef_path = "C:/Users/Eric/Documents/MLE/Projet Velib/dispo Velib/parquet/coef_df.parquet"
        coef_tmp  = coef_path + ".tmp"
        os.makedirs(os.path.dirname(coef_path), exist_ok=True)

        # Tentatives de lecture avec retry (un autre process peut écrire)
        max_retries = 5
        for attempt in range(max_retries):
            try:
                coef_df = pd.read_parquet(coef_path) if os.path.exists(coef_path) else pd.DataFrame()
                break
            except Exception as e_read:
                if attempt < max_retries - 1:
                    logger.warning(
                        f"[Station {station_id}] Lecture coef_df échouée "
                        f"(tentative {attempt + 1}/{max_retries}) : {e_read}"
                    )
                    time.sleep(0.2 * (attempt + 1))  # backoff linéaire
                else:
                    raise

        # Mise à jour : suppression ancienne entrée + ajout nouvelle ligne
        if not coef_df.empty:
            coef_df = coef_df[
                ~((coef_df["station_id"] == station_id) & (coef_df["variable"] == y_variable))
            ]

        coef_df = pd.concat([coef_df, pd.DataFrame([nouvelle_ligne])], ignore_index=True)

        # Écriture atomique :
        # 1. on écrit dans un fichier temporaire .tmp
        # 2. os.replace() est atomique sur Linux et Windows :
        #    le fichier final est soit l'ancien soit le nouveau, jamais corrompu
        coef_df.to_parquet(coef_tmp, index=False)
        os.replace(coef_tmp, coef_path)

        logger.info(
            f"[Station {station_id}] Coefficients sauvegardés ({len(coefs)} params) : {coef_path}"
        )
        log["étapes"]["coef_df"] = {"chemin": coef_path, "params": list(coefs.keys())}

    except Exception as e:
        # Nettoyage du fichier temporaire si l'écriture a échoué
        if os.path.exists(coef_tmp):
            try:
                os.remove(coef_tmp)
            except Exception:
                pass
        logger.warning(f"[Station {station_id}] Erreur sauvegarde coef_df : {e}")
        log["étapes"]["coef_df"] = {"erreur": str(e)}

    # -------------------------------------------------------------------------
    # 7. Évaluation par horizon de prédiction — SARIMAX et Fallback
    #
    # Principe :
    #   - n_eval points de départ tirés aléatoirement sur l'ensemble des données
    #   - Contexte Kalman : 2 semaines avant start_pos
    #   - sm_col neutralisé après start_pos (pas de data leakage)
    #   - Comparaison SARIMAX (filtre de Kalman) vs Fallback (coefficients directs)
    # -------------------------------------------------------------------------
    PAS_24H  = 144
    PAS_2SEM = 144 * 14

    horizons_pas   = list(range(1, PAS_24H + 1))
    horizons_label = [f"{h*10}min" for h in horizons_pas]

    # Fonction interne : niveau exogène (intercept + Σ coef_i * x_i)
    def calc_exog_level(row, coef_dict, const):
        return const + sum(
            coef_dict[c] * float(row[c])
            for c in coef_dict if pd.notna(row[c])
        )

    def points_valides(seed: int = 42) -> list:
        """Points sans NaN sur y et X dans les 24h suivant start_pos,
        avec au moins 2 semaines de recul pour le filtre de Kalman."""
        rng       = np.random.default_rng(seed)
        candidats = []
        for i in range(PAS_2SEM, len(df) - PAS_24H):
            fenetre = df.iloc[i : i + PAS_24H][[y_col] + x_cols]
            if not fenetre.isna().any().any():
                candidats.append(i)
        if not candidats:
            logger.warning(f"[Station {station_id}] Aucun point valide pour l'évaluation")
            return []
        choix = rng.choice(candidats, size=min(n_eval, len(candidats)), replace=False)
        return sorted(choix.tolist())

    def eval_sarimax(idx: int) -> list | None:
        """Prédiction SARIMAX avec filtre de Kalman sur 24h depuis idx."""
        try:
            idx_ctx  = max(0, idx - PAS_2SEM)
            n_ctx    = idx - idx_ctx
            fenetre  = df.iloc[idx_ctx : idx + PAS_24H].copy()

            exog_context  = fenetre[x_cols].iloc[:n_ctx].astype(float)
            exog_future   = fenetre[x_cols].iloc[n_ctx:].astype(float)
            endog_context = df[y_col].iloc[idx_ctx : idx].values

            result_apply = model.apply(
                endog=endog_context,
                exog=exog_context,
                refit=False
            )
            pred = result_apply.get_forecast(
                steps=PAS_24H,
                exog=exog_future
            ).predicted_mean

            return pred.values.tolist()
        except Exception as e:
            logger.warning(f"[Station {station_id}] SARIMAX échoué idx={idx} : {e}")
            return None

    def eval_fallback(idx: int, coef_exog: dict, ar1: float, intercept: float) -> list | None:
        """Prédiction fallback par application directe des coefficients."""
        try:
            df_pred = df.iloc[idx : idx + PAS_24H]

            # Initialisation T-1
            if idx > 0:
                row_prev  = df.iloc[idx - 1]
                y_prev    = float(row_prev[y_col]) if pd.notna(row_prev[y_col]) else 0.0
                exog_prev = calc_exog_level(row_prev, coef_exog, intercept)
            else:
                y_prev    = float(df_pred.iloc[0][sm_col]) if sm_col in df_pred.columns else 0.0
                exog_prev = calc_exog_level(df_pred.iloc[0], coef_exog, intercept)

            preds = []
            for i in range(len(df_pred)):
                row_now  = df_pred.iloc[i]
                exog_now = calc_exog_level(row_now, coef_exog, intercept)
                # Formule SARIMAX : y_t = exog_t + AR1 * (y_{t-1} - exog_{t-1})
                y_hat    = exog_now + ar1 * (y_prev - exog_prev)
                y_hat    = max(0.0, y_hat)  # clip lower=0
                preds.append(y_hat)
                y_prev    = y_hat
                exog_prev = exog_now

            return preds
        except Exception as e:
            logger.warning(f"[Station {station_id}] Fallback échoué idx={idx} : {e}")
            return None

    try:
        pts = points_valides(seed=42)
        logger.info(f"[Station {station_id}] {len(pts)} points d'évaluation")

        erreurs_sarimax  = {h: [] for h in horizons_pas}
        erreurs_fallback = {h: [] for h in horizons_pas}

        for idx in pts:
            y_reel = df[y_col].iloc[idx : idx + PAS_24H].values

            # SARIMAX
            pred_s = eval_sarimax(idx)
            if pred_s is not None:
                for h in horizons_pas:
                    if h <= len(pred_s) and h <= len(y_reel):
                        erreurs_sarimax[h].append(abs(pred_s[h - 1] - float(y_reel[h - 1])))

            # Fallback — coef_exog/ar1/intercept extraits au bloc 7b juste après
            # On les passe en argument pour éviter une dépendance d'ordre dans le code
            # Ils seront disponibles car ce bloc est exécuté après le bloc 7b
            pred_f = eval_fallback(idx, coef_exog_eval, ar1_eval, intercept_eval)
            if pred_f is not None:
                for h in horizons_pas:
                    if h <= len(pred_f) and h <= len(y_reel):
                        erreurs_fallback[h].append(abs(pred_f[h - 1] - float(y_reel[h - 1])))

        col_sarimax  = f"{y_variable}_MAE"
        col_fallback = f"{y_variable}_MAE_fallback"

        mae_detail_sarimax  = {
            horizons_label[h - 1]: round(float(np.mean(v)), 4) if v else None
            for h, v in erreurs_sarimax.items()
        }
        mae_detail_fallback = {
            horizons_label[h - 1]: round(float(np.mean(v)), 4) if v else None
            for h, v in erreurs_fallback.items()
        }

        horizons_cles = {"30min": 3, "1h": 6, "6h": 36, "12h": 72, "24h": 144}
        résumé = {
            label: {
                "sarimax":  mae_detail_sarimax.get(f"{pas*10}min"),
                "fallback": mae_detail_fallback.get(f"{pas*10}min")
            }
            for label, pas in horizons_cles.items()
        }

        logger.info(f"[Station {station_id}] MAE résumé : {résumé}")
        log["étapes"]["évaluation"] = {
            "n_points":            len(pts),
            "MAE_résumé":          résumé,
            "MAE_sarimax_detail":  mae_detail_sarimax,
            "MAE_fallback_detail": mae_detail_fallback
        }

    except Exception as e:
        msg = f"Erreur évaluation : {e}"
        logger.error(f"[Station {station_id}] {msg}")
        log["étapes"]["évaluation"] = {"erreur": msg}
        mae_detail_sarimax  = {}
        mae_detail_fallback = {}
        
    # -------------------------------------------------------------------------
    # 8. Mise à jour de model_eval_df
    #    Colonnes : station_id | horizon | mecha_MAE | ebike_MAE mecha_MAE_fallback | ebike_MAE_fallback 
    #    On enrichit le fichier existant à chaque run
    # -------------------------------------------------------------------------
    try:
        lignes = []
        for h in horizons_pas:
            lignes.append({
                "station_id": station_id,
                "horizon":    horizons_label[h - 1],
                col_sarimax:  mae_detail_sarimax.get(horizons_label[h - 1]),
                col_fallback: mae_detail_fallback.get(horizons_label[h - 1]),
            })
        result_df = pd.DataFrame(lignes)

        eval_path = os.path.join(models_path, "logs", "model_eval_train_df.parquet")
        eval_tmp  = eval_path + ".tmp"
        os.makedirs(os.path.dirname(eval_path), exist_ok=True)

        # Lecture avec retry
        max_retries = 5
        for attempt in range(max_retries):
            try:
                eval_df = pd.read_parquet(eval_path) if os.path.exists(eval_path) else pd.DataFrame()
                break
            except Exception as e_read:
                if attempt < max_retries - 1:
                    logger.warning(
                        f"[Station {station_id}] Lecture model_eval_train_df échouée "
                        f"(tentative {attempt + 1}/{max_retries}) : {e_read}"
                    )
                    time.sleep(0.2 * (attempt + 1))
                else:
                    raise

        if eval_df.empty:
            # Première écriture : result_df directement
            eval_df = result_df
        else:
            # Isoler les lignes existantes de cette station
            mask_station = eval_df["station_id"] == station_id
            eval_autres  = eval_df[~mask_station].copy()
            eval_station = eval_df[mask_station].copy()

            if eval_station.empty:
                # Station jamais enregistrée : ajout direct
                eval_df = pd.concat([eval_autres, result_df], ignore_index=True)
            else:
                # Station déjà présente : on met à jour uniquement les colonnes
                # du y_variable en cours, en préservant les colonnes de l'autre variable
                # Suppression des anciennes colonnes du y_variable en cours
                cols_a_supprimer = [c for c in [col_sarimax, col_fallback] if c in eval_station.columns]
                eval_station = eval_station.drop(columns=cols_a_supprimer)

                # Merge sur station_id + horizon pour réinjecter les nouvelles valeurs
                eval_station = eval_station.merge(
                    result_df[["station_id", "horizon", col_sarimax, col_fallback]],
                    on=["station_id", "horizon"],
                    how="left"
                )
                eval_df = pd.concat([eval_autres, eval_station], ignore_index=True)

        eval_df.to_parquet(eval_tmp, index=False)
        os.replace(eval_tmp, eval_path)

        logger.info(f"[Station {station_id}] model_eval_train_df mis à jour : {eval_path}")
        log["étapes"]["model_eval_train_df"] = {"chemin": eval_path, "lignes_total": len(eval_df)}

    except Exception as e:
        if os.path.exists(eval_tmp):
            try:
                os.remove(eval_tmp)
            except Exception:
                pass
        logger.warning(f"[Station {station_id}] Erreur sauvegarde model_eval_train_df : {e}")
        log["étapes"]["model_eval_train_df"] = {"erreur": str(e)}

    # -------------------------------------------------------------------------
    # 9. Sauvegarde du modèle
    # -------------------------------------------------------------------------
    try:
        date_str  = datetime.now().strftime("%Y_%m_%d")
        model_dir = os.path.join(models_path, "sarimax", f"model_{station_id}_{y_variable}_{date_str}")
        os.makedirs(model_dir, exist_ok=True)
        model_file = os.path.join(model_dir, "model.pkl")

        with open(model_file, "wb") as f:
            pickle.dump(model, f)

        logger.info(f"[Station {station_id}] Modèle sauvegardé : {model_file}")
        log["étapes"]["sauvegarde_modèle"] = {"chemin": model_file}
    except Exception as e:
        logger.warning(f"[Station {station_id}] Erreur sauvegarde modèle : {e}")
        log["étapes"]["sauvegarde_modèle"] = {"erreur": str(e)}
       

    # -------------------------------------------------------------------------
    # 10. Sauvegarde du log JSON
    # -------------------------------------------------------------------------
    def json_serializable(obj):
        """Convertit les types numpy non sérialisables en types Python natifs."""
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, dict):
            return {k: json_serializable(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [json_serializable(i) for i in obj]
        return obj

    try:
        log_dir  = os.path.join(models_path, "logs")
        os.makedirs(log_dir, exist_ok=True)
        date_str = datetime.now().strftime("%Y_%m_%d")
        log_file = os.path.join(log_dir, f"log_{station_id}_{y_variable}_{date_str}.json")

        log["status"]            = "success"
        log["date_entrainement"] = date_str
        log["params_sarimax"]    = merged_params

        with open(log_file, "w", encoding="utf-8") as f:
            json.dump(json_serializable(log), f, ensure_ascii=False, indent=2)

        logger.info(f"[Station {station_id}] Log sauvegardé : {log_file}")

    except Exception as e:
        logger.warning(f"[Station {station_id}] Erreur sauvegarde log : {e}")

    return model, log