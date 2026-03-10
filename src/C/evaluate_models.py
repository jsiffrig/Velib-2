
# =============================================================================

def inference_sarimax(
    X_df: pd.DataFrame,
    station_id: int,
    y_variable: str,
    start_index: int,
    model,
    horizon: int = 144
) -> tuple[pd.Series, dict]:
    """
    Prédiction SARIMAX avec filtre de Kalman via le modèle fitté.
    Simule les conditions réelles d'inférence :
    - 2 semaines de contexte avant start_index pour initialiser le filtre de Kalman
    - sm_col neutralisé après start_index (pas de data leakage)

    Paramètres :
        X_df        : DataFrame complet avec features
        station_id  : identifiant de la station
        y_variable  : 'mecha' ou 'ebike'
        start_index : position de départ dans X_df (entier)
        model       : modèle SARIMAX fitté (SARIMAXResults)
        horizon     : nombre de pas à prédire (défaut 144 = 24h)
    """
    log = {"station_id": station_id, "y_variable": y_variable, "status": "error"}

    if y_variable not in ("mecha", "ebike"):
        msg = f"y_variable doit être 'mecha' ou 'ebike', reçu : '{y_variable}'"
        logger.error(f"[Station {station_id}] [sarimax] {msg}")
        log["message"] = msg
        return pd.Series(dtype=float), log

    sm_col = f"{y_variable}_mean_SM"
    y_col  = f"{y_variable}_mean"
    x_cols = ["temp", "humidity", "holiday", "special_day", "h_sin", "h_cos", "is_WE", sm_col, "is_OK"]
    PAS_2SEM = 144 * 14  # 2 semaines de contexte Kalman

    try:
        if X_df.index.name == "interval":
            df = X_df.reset_index()
        else:
            df = X_df.copy()

        df["interval"] = pd.to_datetime(df["interval"])
        df = df.sort_values("interval").reset_index(drop=True)

        if "h_sin" not in df.columns:
            df["h_sin"] = np.sin(2 * np.pi * df["interval"].dt.hour / 24)
            df["h_cos"] = np.cos(2 * np.pi * df["interval"].dt.hour / 24)
        if "is_WE" not in df.columns:
            df["is_WE"] = (df["interval"].dt.weekday + 1).isin([6, 7]).astype("int8")

    except Exception as e:
        msg = f"Erreur préparation données : {e}"
        logger.error(f"[Station {station_id}] [sarimax] {msg}")
        log["message"] = msg
        return pd.Series(dtype=float), log

    try:
        idx_context_debut = max(0, start_index - PAS_2SEM)
        end_index         = min(start_index + horizon, len(df))
        n_context         = start_index - idx_context_debut

        fenetre = df.iloc[idx_context_debut : end_index].copy()

        exog_context = fenetre[x_cols].iloc[:n_context].astype(float)
        exog_future  = fenetre[x_cols].iloc[n_context:].astype(float)
        endog_context = df[y_col].iloc[idx_context_debut : start_index].values

        # Initialisation filtre de Kalman + prédiction
        result_apply = model.apply(
            endog=endog_context,
            exog=exog_context,
            refit=False
        )

        pred = result_apply.get_forecast(
            steps=len(exog_future),
            exog=exog_future
        ).predicted_mean

        predictions = pd.Series(
            pred.clip(lower=0).values,
            index=df["interval"].iloc[start_index:end_index].values,
            name=f"{y_variable}_pred_sarimax"
        )

        log["status"]           = "success"
        log["horizon_effectif"] = len(pred)
        return predictions, log

    except Exception as e:
        msg = f"Erreur inférence SARIMAX : {e}"
        logger.error(f"[Station {station_id}] [sarimax] {msg}")
        log["message"] = msg
        return pd.Series(dtype=float), log


# =============================================================================

def test_inference(
    X_df: pd.DataFrame,
    station_id: int,
    y_variable: str,
    initial_index: int,
    model,
    Coef_df: pd.DataFrame,
    horizon: int = 144,
    n_eval: int = 50,
    models_path: str = "models"
) -> tuple[pd.DataFrame, dict]:
    """
    Évalue et compare SARIMAX vs fallback sur n_eval points de départ.
    Les start_index sont >= initial_index.
    Résultats sauvegardés dans model_eval_test_df.parquet.

    Paramètres :
        X_df          : DataFrame complet avec features
        station_id    : identifiant de la station
        y_variable    : 'mecha' ou 'ebike'
        initial_index : index minimum pour les points de départ
        model         : modèle SARIMAX fitté
        Coef_df       : DataFrame des coefficients en RAM
        horizon       : nombre de pas à prédire (défaut 144 = 24h)
        n_eval        : nombre de points d'évaluation (défaut 50)
        models_path   : répertoire racine des logs
    """
    log = {"station_id": station_id, "y_variable": y_variable, "status": "error"}

    PAS_24H  = 144
    PAS_2SEM = 144 * 14

    y_col  = f"{y_variable}_mean"
    sm_col = f"{y_variable}_mean_SM"
    x_cols = ["temp", "humidity", "holiday", "special_day", "h_sin", "h_cos", "is_WE", sm_col, "is_OK"]

    # -------------------------------------------------------------------------
    # 1. Préparation du DataFrame
    # -------------------------------------------------------------------------
    try:
        if X_df.index.name == "interval":
            df = X_df.reset_index()
        else:
            df = X_df.copy()

        df["interval"] = pd.to_datetime(df["interval"])
        df = df.sort_values("interval").reset_index(drop=True)

        if "h_sin" not in df.columns:
            df["h_sin"] = np.sin(2 * np.pi * df["interval"].dt.hour / 24)
            df["h_cos"] = np.cos(2 * np.pi * df["interval"].dt.hour / 24)
        if "is_WE" not in df.columns:
            df["is_WE"] = (df["interval"].dt.weekday + 1).isin([6, 7]).astype("int8")

    except Exception as e:
        msg = f"Erreur préparation données : {e}"
        logger.error(f"[Station {station_id}] [test_inference] {msg}")
        log["message"] = msg
        return pd.DataFrame(), log

    # -------------------------------------------------------------------------
    # 2. Sélection des points valides >= initial_index
    # -------------------------------------------------------------------------
    rng       = np.random.default_rng(42)
    candidats = []

    # Le point de départ doit avoir au moins PAS_2SEM de recul (Kalman)
    # et PAS_24H devant lui (horizon de prédiction)
    debut_effectif = max(initial_index, PAS_2SEM)

    for i in range(debut_effectif, len(df) - PAS_24H):
        fenetre = df.iloc[i : i + PAS_24H][[y_col] + x_cols]
        if not fenetre.isna().any().any():
            candidats.append(i)

    if not candidats:
        msg = "Aucun point valide trouvé pour l'évaluation"
        logger.warning(f"[Station {station_id}] [test_inference] {msg}")
        log["message"] = msg
        return pd.DataFrame(), log

    points = sorted(
        rng.choice(candidats, size=min(n_eval, len(candidats)), replace=False).tolist()
    )
    logger.info(f"[Station {station_id}] [test_inference] {len(points)} points sélectionnés")

    # -------------------------------------------------------------------------
    # 3. Évaluation SARIMAX et fallback sur chaque point
    # -------------------------------------------------------------------------
    horizons_pas   = list(range(1, PAS_24H + 1))
    horizons_label = [f"{h*10}min" for h in horizons_pas]

    erreurs_sarimax   = {h: [] for h in horizons_pas}
    erreurs_fallback  = {h: [] for h in horizons_pas}

    for idx in points:
        y_reel = df[y_col].iloc[idx : idx + PAS_24H].values

        # --- SARIMAX ---
        pred_sarimax, log_s = inference_sarimax(df, station_id, y_variable, idx, model, horizon)
        if log_s["status"] == "success" and len(pred_sarimax) > 0:
            for h in horizons_pas:
                if h <= len(pred_sarimax) and h <= len(y_reel):
                    erreurs_sarimax[h].append(abs(float(pred_sarimax.iloc[h - 1]) - float(y_reel[h - 1])))
        else:
            logger.warning(f"[Station {station_id}] [test_inference] SARIMAX échoué idx={idx}")

        # --- Fallback ---
        pred_fallback, log_f = inference_fallback(df, station_id, y_variable, idx, Coef_df, horizon)
        if log_f["status"] == "success" and len(pred_fallback) > 0:
            for h in horizons_pas:
                if h <= len(pred_fallback) and h <= len(y_reel):
                    erreurs_fallback[h].append(abs(float(pred_fallback.iloc[h - 1]) - float(y_reel[h - 1])))
        else:
            logger.warning(f"[Station {station_id}] [test_inference] Fallback échoué idx={idx}")

    # -------------------------------------------------------------------------
    # 4. Calcul MAE par horizon
    # -------------------------------------------------------------------------
    col_sarimax  = f"{y_variable}_MAE"
    col_fallback = f"{y_variable}_MAE_fallback"

    lignes = []
    for h in horizons_pas:
        lignes.append({
            "station_id":  station_id,
            "horizon":     horizons_label[h - 1],
            col_sarimax:   round(float(np.mean(erreurs_sarimax[h])),  4) if erreurs_sarimax[h]  else None,
            col_fallback:  round(float(np.mean(erreurs_fallback[h])), 4) if erreurs_fallback[h] else None,
        })

    result_df = pd.DataFrame(lignes)

    # Résumé aux horizons clés pour le log
    horizons_cles = {"30min": 3, "1h": 6, "6h": 36, "12h": 72, "24h": 144}
    résumé = {
        label: {
            "sarimax":  result_df.loc[result_df["horizon"] == f"{pas*10}min", col_sarimax].iloc[0],
            "fallback": result_df.loc[result_df["horizon"] == f"{pas*10}min", col_fallback].iloc[0]
        }
        for label, pas in horizons_cles.items()
    }
    logger.info(f"[Station {station_id}] [test_inference] MAE résumé : {résumé}")

    # -------------------------------------------------------------------------
    # 5. Mise à jour de model_eval_test_df.parquet — écriture atomique
    # -------------------------------------------------------------------------
    eval_path = os.path.join(models_path, "logs", "model_eval_test_df.parquet")
    eval_tmp  = eval_path + ".tmp"
    os.makedirs(os.path.dirname(eval_path), exist_ok=True)

    try:
        # Lecture avec retry
        max_retries = 5
        for attempt in range(max_retries):
            try:
                eval_df = pd.read_parquet(eval_path) if os.path.exists(eval_path) else pd.DataFrame()
                break
            except Exception as e_read:
                if attempt < max_retries - 1:
                    logger.warning(
                        f"[Station {station_id}] Lecture model_eval_test_df échouée "
                        f"(tentative {attempt + 1}/{max_retries}) : {e_read}"
                    )
                    time.sleep(0.2 * (attempt + 1))
                else:
                    raise

        # Suppression des anciennes entrées station + variable
        if not eval_df.empty:
            eval_df = eval_df[
                ~((eval_df["station_id"] == station_id) &
                  (eval_df[col_sarimax].notna() | eval_df.get(col_fallback, pd.Series(dtype=float)).notna()))
            ] if col_sarimax in eval_df.columns else eval_df

        # Pour conserver les colonnes de l'autre variable si elles existent déjà
        if not eval_df.empty and "station_id" in eval_df.columns:
            eval_df = eval_df[eval_df["station_id"] != station_id]

        eval_df = pd.concat([eval_df, result_df], ignore_index=True)

        # Écriture atomique
        eval_df.to_parquet(eval_tmp, index=False)
        os.replace(eval_tmp, eval_path)

        logger.info(f"[Station {station_id}] model_eval_test_df mis à jour : {eval_path}")
        log["étapes_eval"] = {"chemin": eval_path, "lignes_total": len(eval_df)}

    except Exception as e:
        if os.path.exists(eval_tmp):
            try:
                os.remove(eval_tmp)
            except Exception:
                pass
        logger.warning(f"[Station {station_id}] Erreur sauvegarde model_eval_test_df : {e}")

    log["status"]   = "success"
    log["résumé"]   = {k: {sk: float(sv) if sv is not None else None for sk, sv in v.items()} for k, v in résumé.items()}
    log["n_points"] = len(points)
    
    return result_df, log