import os
import pandas as pd
import numpy as np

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
    df = pd.merge(df, context_df[['interval', 'hour', 'weekday', 'is_holiday', 'is_special']], on='interval', how='inner')

    # 2. Calcul des poids exponentiels
    # La formule : Poids = exp(-lambda * jours_ecoules)
    # lambda = ln(2) / demi_vie
    lam = np.log(2) / demi_vie_jours
    max_date = df["interval"].max()
    jours_ecoules = (max_date - df["interval"]).dt.total_seconds() / (24 * 3600)
    df["weight"] = np.exp(-lam * jours_ecoules)

    # Fonction interne pour calculer rapidement la moyenne pondérée
    def calc_weighted_mean(data, group_cols, y_col):
        # (Somme des Poids * Valeur) / (Somme des Poids)
        grouped = data.groupby(group_cols)
        sum_wx = (grouped[y_col] * grouped["weight"]).sum() # Approximation rapide si index alignés, sinon :
        
        # Version vectorisée 100% safe :
        tmp = data[group_cols + [y_col, "weight"]].copy()
        tmp["wx"] = tmp[y_col] * tmp["weight"]
        agg = tmp.groupby(group_cols)[["wx", "weight"]].sum()
        return (agg["wx"] / agg["weight"]).rename(f"{y_col}_SM")

    # 3. Création des grilles d'agrégation
    mask_normal = (df["is_special"] == 0) & (df["is_holiday"] == 0)
    mask_special = (df["is_special"] == 1)
    mask_vacance = (df["is_special"] == 0) & (df["is_holiday"] == 1)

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
        names=["hour", "weekday", "is_holiday", "is_special"]
    ).to_frame(index=False)
    grid.insert(0, "station_id", station_id)

    # 5. Application des règles et Fallbacks
    for y in y_vars:
        # Initialisation de la colonne cible
        y_sm = f"{y}_SM"
        grid[y_sm] = np.nan
        
        # Jointures pour récupérer les stats calculées
        grid = grid.merge(stats[y]["normal_hw"], on=["hour", "weekday"], how="left")
        grid = grid.merge(stats[y]["normal_h"].rename(f"{y}_norm_h"), on="hour", how="left")
        grid = grid.merge(stats[y]["special_h"].rename(f"{y}_spec_h"), on="hour", how="left")
        grid = grid.merge(stats[y]["vacance_h"].rename(f"{y}_vac_h"), on="hour", how="left")
        grid = grid.merge(stats[y]["global_h"].rename(f"{y}_glob_h"), on="hour", how="left")

        # Règle Normal
        cond_norm = (grid["is_special"] == 0) & (grid["is_holiday"] == 0)
        grid.loc[cond_norm, y_sm] = grid.loc[cond_norm, y_sm].fillna(grid[f"{y}_SM"]).fillna(grid[f"{y}_norm_h"])

        # Règle Spécial
        cond_spec = (grid["is_special"] == 1)
        grid.loc[cond_spec, y_sm] = grid.loc[cond_spec, y_sm].fillna(grid[f"{y}_spec_h"])

        # Règle Vacance
        cond_vac = (grid["is_special"] == 0) & (grid["is_holiday"] == 1)
        grid.loc[cond_vac, y_sm] = grid.loc[cond_vac, y_sm].fillna(grid[f"{y}_vac_h"])

        # Fallback Global ultime pour les NaN restants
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