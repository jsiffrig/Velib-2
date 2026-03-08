import pandas as pd
import numpy as np
import os
import json
import gc
import glob
import logging
from datetime import datetime, timedelta
import time
import uuid
import subprocess






def compute_time_weighted_means(raw_df: pd.DataFrame,
                                y_cols: list[str],
                                interval: int = 60) -> pd.DataFrame:
    """
    Calcule les moyennes pondérées par le temps pour les intervalles observés uniquement.

    Stratégie
    ---------
    Pour chaque station et chaque intervalle contenant au moins un log :
        - Injecter une observation artificielle à interval_start
          avec la dernière valeur connue AVANT cet intervalle.
        - Puis calculer les durées jusqu'au prochain timestamp dans l'intervalle.
    Cela évite :
        - l'explosion des segments
        - la construction d'une grille complète station × temps

    Les intervalles manquants seront traités ultérieurement par forward-fill sur y_last.

    Paramètres
    ----------
    raw_df : DataFrame
        Doit contenir :
            - station_id
            - timestamp
            - y_cols variables d'état

    y_cols : list[str]
        Variables à moyenner (mechanical, ebike, borne_dispo...)

    interval : int
        Taille de l'intervalle en minutes

    Retourne
    --------
    DataFrame indexé par (station_id, interval)
        Colonnes : *_mean (moyennes pondérées par le temps)
    """

    df = raw_df.sort_values(["station_id", "timestamp"]).copy()
    interval_td = pd.Timedelta(minutes=interval)

    # ------------------------------------------------------------
    # 1) Assigner chaque log à un bucket d'intervalle (floor)
    # ------------------------------------------------------------
    df["interval"] = df["timestamp"].dt.floor(f"{interval}min")
    df["interval_end"] = df["interval"] + interval_td

    # ------------------------------------------------------------
    # 2) Construire une ligne par (station, intervalle) observé
    # ------------------------------------------------------------
    interval_starts = (
        df[["station_id", "interval"]]
        .drop_duplicates()
        .sort_values(["interval", "station_id"])   # requis pour merge_asof
    )

    # ------------------------------------------------------------
    # 3) Trouver la dernière valeur connue AVANT interval_start
    # ------------------------------------------------------------
    df_sorted = df.sort_values(["timestamp", "station_id"])

    init_vals = pd.merge_asof(
        interval_starts,
        df_sorted[["station_id", "timestamp"] + y_cols],
        left_on="interval",
        right_on="timestamp",
        by="station_id",
        direction="backward"
    )

    # ------------------------------------------------------------
    # 3b) Gérer le premier intervalle d'une station (pas d'état antérieur)
    # ------------------------------------------------------------
    first_vals = df.groupby("station_id")[y_cols].first()

    for col in y_cols:
        init_vals[col] = init_vals[col].fillna(
            init_vals["station_id"].map(first_vals[col])
        )

    # Timestamp artificiel = interval
    init_vals["timestamp"] = init_vals["interval"]
    init_vals = init_vals[["station_id", "timestamp"] + y_cols]

    # ------------------------------------------------------------
    # 4) Concaténer les lignes injectées avec les logs originaux
    # ------------------------------------------------------------
    df_aug = pd.concat(
        [init_vals,                                   # injectées en premier
         df[["station_id", "timestamp"] + y_cols]],   # vraies valeurs en second
        ignore_index=True
    )

    # Supprimer les doublons (si un log existe déjà exactement à interval)
    df_aug = df_aug.drop_duplicates(
        subset=["station_id", "timestamp"],
        keep="last"  # garde la vraie valeur en cas de doublon
    )

    df_aug = df_aug.sort_values(["station_id", "timestamp"])

    # Recalculer les informations d'intervalle
    df_aug["interval"] = df_aug["timestamp"].dt.floor(f"{interval}min")
    df_aug["interval_end"] = df_aug["interval"] + interval_td

    # ------------------------------------------------------------
    # 5) Calculer la durée jusqu'au prochain timestamp DANS l'intervalle
    # ------------------------------------------------------------
    df_aug["ts_next"] = df_aug.groupby("station_id")["timestamp"].shift(-1)

    # Correction du dernier intervalle :
    # si ts_next est NaT → utiliser le dernier timestamp réel de la station
    last_ts = df_aug.groupby("station_id")["timestamp"].transform("max")
    df_aug["ts_next"] = df_aug["ts_next"].fillna(last_ts)

    # Borner le prochain timestamp à interval_end
    df_aug["ts_next"] = df_aug["ts_next"].clip(upper=df_aug["interval_end"])

    # Durée en secondes
    df_aug["dt"] = (
        df_aug["ts_next"] - df_aug["timestamp"]
    ).dt.total_seconds().clip(lower=0)

    # Conserver uniquement les durées positives
    df_aug = df_aug[df_aug["dt"] > 0]

    # ------------------------------------------------------------
    # 6) Sommes pondérées par intervalle observé
    # ------------------------------------------------------------
    for col in y_cols:
        df_aug[col + "_w"] = df_aug[col] * df_aug["dt"]

    # On groupe pour obtenir la somme pondérée ET la durée totale couverte
    agg_group = df_aug.groupby(["station_id", "interval"])
    
    # Somme des (valeur * durée)
    weighted_sum = agg_group[[c + "_w" for c in y_cols]].sum()
    
    # Durée totale réelle en secondes pour chaque groupe
    # (Équivalent à la somme des dt dans l'intervalle)
    total_duration_sec = agg_group["dt"].sum()

    # Calcul de la moyenne : Somme pondérée / Durée totale
    # On utilise .div(axis=0) pour diviser chaque colonne par la série de durée
    weighted_means = weighted_sum.div(total_duration_sec, axis=0)

    weighted_means.columns = [
        c.replace("_w", "_mean") for c in weighted_means.columns
    ]

    return weighted_means






def extend_is_ok_zero(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Prolonge les is_OK=0 si les stocks (mecha/ebike) ne bougent pas.
    """
    if df.empty:
        return df, {
            "is_ok_fix_stations": 0,
            "is_ok_fix_intervals": 0,
            "is_ok_fix_station_ids": []
        }

    df = df.copy().sort_values(["station_id", "interval"])

    # On considère par défaut que la station est OK
    df["is_OK"] = df["is_OK"].fillna(1)

    # Mémorisation de l'état initial
    initial_is_ok = df["is_OK"].copy()
    initial_zeros = (initial_is_ok == 0).sum()

    # Calcul de l'inactivité
    group = df.groupby("station_id")
    df["no_change"] = (
        (group["mecha_last"].diff() == 0) &
        (group["ebike_last"].diff() == 0)
    ).fillna(False)

    # Propagation forward
    is_ok_val = df["is_OK"].values
    no_change_val = df["no_change"].values
    station_ids = df["station_id"].values

    for i in range(1, len(df)):
        if station_ids[i] == station_ids[i-1]:
            if is_ok_val[i-1] == 0 and no_change_val[i]:
                is_ok_val[i] = 0

    # Propagation backward
    for i in range(len(df) - 2, -1, -1):
        if station_ids[i] == station_ids[i+1]:
            if is_ok_val[i+1] == 0 and no_change_val[i+1]:
                is_ok_val[i] = 0

    df["is_OK"] = is_ok_val

    # --- Statistiques ---
    final_zeros = (df["is_OK"] == 0).sum()
    diff_zeros = final_zeros - initial_zeros

    # Stations où AU MOINS UN nouvel is_OK=0 a été ajouté
    newly_zero_mask = (df["is_OK"] == 0) & (initial_is_ok == 1)
    affected_station_ids = sorted(df.loc[newly_zero_mask, "station_id"].unique())

    fix_summary = {
        "is_ok_fix_stations": len(affected_station_ids),
        "is_ok_fix_intervals": int(diff_zeros),
        "is_ok_fix_station_ids": affected_station_ids
    }

    return df.drop(columns=["no_change"]), fix_summary









def detect_and_mask_data_gaps(df: pd.DataFrame, temps_sans_log_minutes: int = 15) -> tuple[pd.DataFrame, dict]:
    """
    Identifie les coupures de flux (100% de stabilité réseau) et masque par NaN.
    """
    # Calcule l'intervalle en minutes
    freq = pd.Series(df["interval"].unique()).sort_values().diff().iloc[0]
    
    if df.empty or "mecha_last" not in df.columns:
        return df, {"gap_intervals_masked": 0, "gap_segments": []}

    df = df.copy().sort_values(["interval", "station_id"])
    
    # 1. Calculer les deltas par station
    # On utilise groupby pour ne pas comparer la station A avec la station B
    group_st = df.groupby("station_id")
    df["delta_mech"] = group_st["mecha_last"].diff().abs()
    df["delta_elec"] = group_st["ebike_last"].diff().abs()
    
    # 2. Analyser l'activité globale par intervalle
    # Un intervalle est "suspect" si la somme des mouvements de TOUTES les stations est 0
    # On ignore le premier intervalle du dataset (NaN après diff)
    activity_by_int = df.groupby("interval").agg({
        "delta_mech": "sum",
        "delta_elec": "sum"
    })
    
    is_frozen_series = (activity_by_int["delta_mech"] == 0) & (activity_by_int["delta_elec"] == 0)
    
    # 3. Identification des segments de gel
    # On crée des groupes de blocs consécutifs de "gel"
    frozen_intervals = is_frozen_series[is_frozen_series].index
    if frozen_intervals.empty:
        return df.drop(columns=["delta_mech", "delta_elec"]), {"gap_intervals_masked": 0, "gap_segments": []}

    # Logique de regroupement des segments
    temp_df = pd.DataFrame(index=frozen_intervals)
    temp_df['diff'] = temp_df.index.to_series().diff()
    
    # Nouveau segment si l'écart > fréquence
    temp_df['segment_id'] = (temp_df['diff'] > freq).cumsum()
    
    intervals_to_mask = []
    final_segments_desc = []
    
    threshold_td = pd.Timedelta(minutes=temps_sans_log_minutes)
    
    for _, seg_data in temp_df.groupby('segment_id'):
        start = seg_data.index.min()
        end = seg_data.index.max()
        duration = end - start
        
        if duration >= threshold_td:
            intervals_to_mask.extend(seg_data.index.tolist())
            final_segments_desc.append(f"{start} à {end} ({duration})")

    # 4. Application du masque
    masked_count = len(intervals_to_mask)
    if masked_count > 0:
        cols_to_null = ["mecha_mean", "mecha_last", "ebike_mean", "ebike_last"]
        df.loc[df["interval"].isin(intervals_to_mask), cols_to_null] = np.nan

    summary = {
        "gap_intervals_masked": masked_count,
        "gap_segments": final_segments_desc
    }

    return df.drop(columns=["delta_mech", "delta_elec"]), summary






def update_aggregation(
    raw_df: pd.DataFrame,
    agg_df: pd.DataFrame | None,
    info_df: pd.DataFrame,
    interval: int = 10,
) -> pd.DataFrame:
    """
    Incrément multi-stations.

    - Recalcule uniquement dernier interval + nouveaux.
    - Propagation état si aucun log.
    ----------
    raw_df : DataFrame
        station_id, timestamp, mechanical, ebike, is_OK

    agg_df : DataFrame or None
        Previous aggregation

    info_df : DataFrame 
        info des stations   

    interval : int
        Interval length in minutes

    Returns
    -------
    Complete station_id × interval aggregated DataFrame
    """
    t0 = time.time()
    
    if raw_df.empty and agg_df is not None:
        print("raw_df is empty")
        return agg_df

    raw_df = raw_df.copy()
    raw_df["timestamp"] = pd.to_datetime(raw_df["timestamp"])

    raw_df = (
        raw_df.sort_values(["station_id", "timestamp"])
              .drop_duplicates(["station_id", "timestamp"], keep="last")
    )

    stations = info_df["station_id"].unique()  
    # On ne garde que les staions valides
    raw_df = raw_df[raw_df["station_id"].isin(stations)].copy()

    interval_td = pd.Timedelta(minutes=interval)

    # ==========================================================
    #  Determine le starting point et injecte le dernier état
    # ==========================================================

    if agg_df is None or agg_df.empty:
        last_interval = None
        agg_df = pd.DataFrame()
    else:
        # 1. On prend le max par défaut (Cas nominal)
        candidate_ts = agg_df["interval"].max()
        
        # 2. On compte les NaN sur cet intervalle pour les colonnes critiques
        # On vérifie uniquement les colonnes 'last' qui sont les piliers du ffill
        last_row_nans = agg_df[agg_df["interval"] == candidate_ts][["mecha_last", "ebike_last"]].isna().sum().sum()
        
        # 3. Si 0 NaN, on valide le cas nominal
        if last_row_nans == 0:
            last_interval = candidate_ts
        else:
            # 4. Cas exceptionnel : On remonte en arrière
            print(f"NaN détectés ({last_row_nans}) sur l'intervalle {candidate_ts}. Recherche d'un point de reprise sain...")
            
            # On récupère les intervalles uniques triés (décroissant)
            all_intervals = sorted(agg_df["interval"].dropna().unique(), reverse=True)
            
            found_clean = False
            for dt in all_intervals:
                # Vérification de l'intégrité de l'intervalle dt
                if agg_df[agg_df["interval"] == dt][["mecha_last", "ebike_last"]].isna().sum().sum() == 0:
                    last_interval = dt
                    found_clean = True
                    print(f"Point de reprise sain trouvé à : {dt}")
                    break          
            
            if found_clean:
                # CHECK DE COMPLÉTUDE
                # Le timestamp le plus ancien de notre batch brut
                raw_start = pd.to_datetime(raw_df["timestamp"]).min()
                
                # Si le batch commence APRÈS le point de reprise, on a un trou irrécupérable ici
                if raw_start > pd.to_datetime(last_interval):
                    print(f"⚠️ Rupture de flux : last_interval={last_interval} mais le batch commence à {raw_start}")
                    return agg_df[agg_df["interval"] <= last_interval].copy(), {"status": "NEED_CATCHUP", "required_from": last_interval}
            else:    
                # On retourne un signal spécifique (agg_df inchangé + flag d'erreur)
                print("Aucun intervalle 100% sain trouvé dans agg_df. Reconstruction totale requise.")
                return pd.DataFrame(), {"status": "NEED_CATCHUP"}
                

    print("update_aggregation")
    print("last_interval = ", last_interval)    
        
    if last_interval is not None:
        # On ne garde que ce qui nous intéresse dans rw_df
        raw_df = raw_df[raw_df["timestamp"] >= last_interval].copy()

        # Dernier état connu par station    
        last_states = (
            agg_df.sort_values("interval")
                  .groupby("station_id")
                  .last()[["mecha_last", "ebike_last", "is_OK"]]
                  .reset_index()
        )

        # Injecter état précédent pour continuité
        inject_rows = []

        # On prépare le DataFrame d'injection directement depuis last_states
        inject_df = last_states.rename(columns={
            "mecha_last": "mechanical",
            "ebike_last": "ebike"
        })
        
        # On fixe le timestamp pour toutes les lignes d'un coup
        inject_df["timestamp"] = last_interval
        
        # On s'assure que les colonnes sont dans le bon ordre 
        inject_df = inject_df[["station_id", "timestamp", "mechanical", "ebike", "is_OK"]]
        
        # Concaténation et dédoublonnage 
        raw_df = pd.concat([inject_df, raw_df], ignore_index=True)
        raw_df = raw_df.drop_duplicates(subset=["station_id", "timestamp"], keep="last" )
        raw_df = raw_df.sort_values(["station_id", "timestamp"])

    # création de la colonne interval
    raw_df["interval"] = raw_df["timestamp"].dt.floor(f"{interval}min")
    
    # ============================================================
    # AGREGATION
    # ============================================================

    y_cols = ["mechanical", "ebike"]
    means = compute_time_weighted_means(raw_df, y_cols, interval)
    means = means.rename(columns={"mechanical_mean": "mecha_mean"})
    last_vals = (
        raw_df.groupby(["station_id", "interval"]).agg(
             mecha_last=("mechanical", "last"),
             ebike_last=("ebike", "last"),
             is_OK=("is_OK", "last")
    ))
    print("Les moyennes pondérées ont été calculées")  
    df =last_vals.join(means).reset_index()
        
     # Création de la grille complète station × intervalle
    display(raw_df)
    intervals = pd.date_range(start=raw_df["interval"].min(), end=raw_df["interval"].max(), freq=f"{interval}min")
    grid = pd.MultiIndex.from_product([stations, intervals], names=["station_id", "interval"])
    full_df = pd.DataFrame(index=grid).reset_index()
    
    # Fusion avec les données observées
    df = pd.merge(full_df, df, on=["station_id", "interval"], how="left")
    df.sort_values(["station_id", "interval"], inplace=True)

    # --- AMORÇAGE INITIAL (Cas agg_df initial ou vide) ---
    if last_interval is None:
        first_interval = intervals.min()
        mask_first = (df["interval"] == first_interval)
        # 1. On initialise le premier intervalle à 0 
        df.loc[mask_first, ["mecha_last", "ebike_last"]] = df.loc[mask_first, ["mecha_last", "ebike_last"]].fillna(0)
        df.loc[mask_first, "is_OK"] = df.loc[mask_first, "is_OK"].fillna(0)

        # 2. On écrase avec la première valeur réelle si elle existe dans raw_df
        first_states = raw_df.sort_values("timestamp").groupby("station_id").first()
        
        # 3. On crée un dictionnaire de mapping pour chaque colonne
        map_mecha = first_states["mechanical"].to_dict()
        map_ebike = first_states["ebike"].to_dict()
        map_ok = first_states["is_OK"].to_dict()

        # 4. On remplit le TOUT PREMIER intervalle de la grille pour chaque station
        # Cela crée le "point d'appui" nécessaire au ffill()
        first_interval = intervals.min()
        mask_first = (df["interval"] == first_interval)
        
        df.loc[mask_first, "mecha_last"] = df.loc[mask_first, "mecha_last"].fillna(df.loc[mask_first, "station_id"].map(map_mecha))
        df.loc[mask_first, "ebike_last"] = df.loc[mask_first, "ebike_last"].fillna(df.loc[mask_first, "station_id"].map(map_ebike))
        df.loc[mask_first, "is_OK"] = df.loc[mask_first, "is_OK"].fillna(df.loc[mask_first, "station_id"].map(map_ok))
        
    # Remplir les valeurs manquantes par la dernière valeur non manquante, groupé par "station_id"
    # Remplissage intelligent
    df['mecha_last'] = df.groupby('station_id')['mecha_last'].ffill()
    df['ebike_last'] = df.groupby('station_id')['ebike_last'].ffill()
    # Si la moyenne est manquante (pas de données dans l'intervalle), 
    # alors la moyenne est égale à la dernière valeur connue (statique)
    df['mecha_mean'] = df['mecha_mean'].fillna(df['mecha_last'])
    df['ebike_mean'] = df['ebike_mean'].fillna(df['ebike_last'])
    
    print("agglomération effectuée") 
    print("Nombre de NaN :", df.isna().sum().sum())

    # traitement des is_OK
    df, is_ok_summary = extend_is_ok_zero(df)
    print("is_OK étendu") 

    # Détection des trous de flux (NaN)
    time_witout_log_minutes = 15
    if last_interval is None: 
        last_interval = df["interval"].min()
    if (df["interval"].max() - last_interval) > timedelta(minutes=time_witout_log_minutes):
        df, gap_summary = detect_and_mask_data_gaps(df, time_witout_log_minutes)
    else:
        gap_summary={}

    # ============================================================
    # MERGE DANS agg_df
    # ============================================================

    # Supprimer anciens intervalles recalculés
    if not(agg_df.empty):
        agg_df = agg_df[agg_df["interval"] < df["interval"].min()]  

    agg_df = pd.concat([agg_df, df], ignore_index=True)

    summary = {
        "new_last_interval" : agg_df["interval"].max(),
        "rows_added": len(df),
        "intervals_added": df["interval"].nunique(),
        "stations_active": df["station_id"].nunique(),
        "processing_time_sec": round(time.time() - t0, 3),
        "raw_rows": len(raw_df),
    }
    summary.update(is_ok_summary)
    summary.update(gap_summary)
    
    print(summary)
    
    return agg_df.sort_values(["station_id", "interval"]), summary

    


def atomic_parquet_write(df: pd.DataFrame, final_path: str):
    """Écriture atomique d'un fichier Parquet."""
    tmp_path = final_path + f".tmp.{uuid.uuid4().hex}"
    df.to_parquet(tmp_path, index=False, compression='snappy')
    os.replace(tmp_path, final_path)  # ATOMIQUE






def update_stations_history(
    agg_df: pd.DataFrame, 
    data_path: str
) -> dict:
    """
    Dispatche les nouvelles données agrégées dans les fichiers Parquet 
    individuels par station.
    retourne un dictionaire de log et Agg_df tronqué aux 2 dernières semaines
    """
    t_start = pd.Timestamp.now()
    
    if agg_df.empty:
        return {"status": "skipped", "message": "agg_df is empty"}

    # Colonnes strictement nécessaires pour l'historique de la station
    # On ne garde que l'essentiel : les observations réelles.
    target_cols = [
        'interval', 'is_OK', 
        'mecha_mean', 'mecha_last', 
        'ebike_mean', 'ebike_last'
    ]

    stations = agg_df['station_id'].unique()
    print("nombre de stations : ", len(stations))
    updated_count = 0
    created_count = 0

    # Boucle de mise à jour par station
    for sid in stations:
        # Extraction des données de la station
        new_data = agg_df.loc[agg_df['station_id'] == sid, target_cols].copy()
        file_path = os.path.join(data_path, f"station_{int(sid)}.parquet")
        
        if os.path.exists(file_path):
            # Charger l'historique
            hist_df = pd.read_parquet(file_path)
            
            # Suppression des doublons/intervalles partiels (idempotence)
            # On retire de l'historique tout ce qui est présent dans le nouveau batch
            hist_df = hist_df[~hist_df['interval'].isin(new_data['interval'])]
            
            # Fusion et tri temporel
            final_df = pd.concat([hist_df, new_data], ignore_index=True).sort_values('interval')
            updated_count += 1
        else:
            # Premier enregistrement pour cette station
            final_df = new_data.sort_values('interval')
            created_count += 1
            
        # Sauvegarde 
        atomic_parquet_write(final_df, file_path)

    duration = (pd.Timestamp.now() - t_start).total_seconds()
    
    print("files_created", created_count)
    print("files_updated", updated_count)
    print("dispatch_duration_sec", round(duration, 3))
    
    return {
        "stations_processed": len(stations),
        "files_created": created_count,
        "files_updated": updated_count,
        "dispatch_duration_sec": round(duration, 3)
    }


def dvc_snapshot():
    # 1) Snapshot de l’état actuel
    subprocess.run(["dvc", "commit"], check=True)
    # 2) Push vers DagsHub
    subprocess.run(["dvc", "push"], check=True)
    # 3) Nettoyage des anciennes versions
    subprocess.run(["dvc", "gc", "-w", "-c"], check=True)






def get_startup_history(info_df, days=14):
    """
    Reconstruit agg_df à partir des fichiers individuels par station.
    Vérifie la présence de toutes les stations listées dans info_df.
    """
    start_limit = datetime.now() - timedelta(days=days)
    all_chunks = []
    
    # 1. Identifier les stations attendues
    expected_station_ids = set(info_df['station_id'].unique())
    found_station_ids = set()
    missing_stations = []

    logger.info(f"Démarrage de la reconstruction de l'historique ({days} jours)...")

    # 2. Parcourir les fichiers existants
    files = glob.glob(os.path.join(HISTORY_DIR, "station_*.parquet"))
    
    for f in files:
        try:
            # Extraction rapide de l'ID depuis le nom du fichier pour comparaison
            # station_1234.parquet -> 1234
            fname = os.path.basename(f)
            sid = int(fname.replace("station_", "").replace(".parquet", ""))
            
            if sid in expected_station_ids:
                df_s = pd.read_parquet(f)
                if not df_s.empty and 'interval' in df_s.columns:
                    # Filtrage temporel immédiat pour économiser la RAM
                    filtered_df = df_s[df_s['interval'] >= start_limit].copy()
                    if not filtered_df.empty:
                        # On s'assure que station_id est bien présent (pour la concaténation)
                        filtered_df['station_id'] = sid
                        all_chunks.append(filtered_df)
                
                found_station_ids.add(sid)
            else:
                # Optionnel : log si on trouve un fichier station qui n'est plus dans info_df
                pass
                
        except Exception as e:
            logger.error(f"Erreur lors du traitement du fichier {f}: {e}")

    # 3. Calculer les stations manquantes
    missing_stations = list(expected_station_ids - found_station_ids)
    
    # Préparation du dictionnaire de statut pour les logs
    startup_status = {
        "expected_count": len(expected_station_ids),
        "found_count": len(found_station_ids),
        "missing_count": len(missing_stations),
        "missing_ids": missing_stations[:10], # On en liste 10 max pour le log
        "status": "OK"
    }

    # 4. Appliquer les règles de sécurité
    if len(missing_stations) > 5:
        startup_status["status"] = "ERROR"
        logger.critical(f"Get history avorté : {len(missing_stations)} stations manquantes (max 5 autorisées).")
        logger.error(f"Stations manquantes : {missing_stations[:10]}")
        return pd.DataFrame(), startup_status

    if not all_chunks:
        startup_status["status"] = "EMPTY_WARNING"
        logger.warning("Aucune donnée d'historique trouvée dans les fichiers station.")
        return pd.DataFrame(), startup_status
    
    # 5. Concaténation finale
    agg_df = pd.concat(all_chunks, ignore_index=True)

    # Tri par intervalle pour faciliter les futurs merges
    agg_df = agg_df.sort_values(['station_id', 'interval'])
    
    # 6. Complétion de la grille station × interval
    # On tronque depuis la fin jusqu'à trouver un interval où toutes les stations sont présentes
    interval_counts = agg_df.groupby("interval")["station_id"].nunique()
    n_stations = len(found_station_ids)
    complete_intervals = interval_counts[interval_counts == n_stations]
    
    if complete_intervals.empty:
        startup_status["status"] = "GRID_WARNING"
        logger.warning("Aucun interval complet trouvé pour toutes les stations.")
        return pd.DataFrame(), startup_status
    
    last_complete_interval = complete_intervals.index.max()
    n_dropped = (interval_counts.index > last_complete_interval).sum()
    
    if n_dropped > 0:
        agg_df = agg_df[agg_df["interval"] <= last_complete_interval]
        logger.warning(f"Grille tronquée : {n_dropped} intervals incomplets supprimés en fin de série (dernier interval complet : {last_complete_interval}).")
    
    startup_status["last_complete_interval"] = last_complete_interval
    startup_status["intervals_dropped"] = n_dropped
   
    logger.info(f"Historique chargé avec succès : {len(agg_df)} lignes pour {len(found_station_ids)} stations.")
    
    return agg_df, startup_status





    def get_raw_data_for_catchup(last_interval):
    """Cherche les fichiers raw journaliers pour combler le vide."""
    # Si agg_df est vide, on cherche tout (dans la limite du raisonnable, 365 jours)
    print("get_raw_data_for_catchup(last_interval)")
    print("last_interval = ", last_interval)
    if last_interval is None:
        lookback = datetime.now() - timedelta(days=365)
    else:
        lookback = last_interval

    all_raw_files = glob.glob(os.path.join(RAW_DIR, "velib_*.parquet"))
    print("all_raw_files :",len(all_raw_files))
    # Filtrage par nom pour ne pas tout charger (velib_YYYY-MM-DD.parquet)
    # On ne garde que les fichiers >= date de lookback
    relevant_files = []
    for f in all_raw_files:
        fname = os.path.basename(f)
        f_date = datetime.strptime(fname[6:16], "%Y-%m-%d")
        if f_date.date() >= lookback.date():
            relevant_files.append(f)
    print("relevant_files :", len(relevant_files))
    if not relevant_files:
        return pd.DataFrame()
        
    dfs = [pd.read_parquet(f) for f in sorted(relevant_files)]
    full_raw = pd.concat(dfs, ignore_index=True)
    
    full_raw['timestamp'] = full_raw['timestamp'].astype(str)
    # Supprimer le fuseau horaire des chaînes
    full_raw['timestamp'] = full_raw['timestamp'].str.split('+').str[0]
    full_raw['timestamp'] = pd.to_datetime(full_raw['timestamp'])
    
    # Filtrage précis par timestamp
    return full_raw[full_raw['timestamp'] > lookback].copy()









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
    # 3. Ajout de hour et weekday
    # ------------------------------------------------------------------
    df["hour"]    = df["interval"].dt.hour
    df["weekday"] = df["interval"].dt.weekday   # lundi=0 ... dimanche=6

    # ------------------------------------------------------------------
    # 4. Interpolation linéaire pour combler les gaps météo
    #    Les lignes non-heure-pile ont NaN après le merge → interpolation
    # ------------------------------------------------------------------
    try:
        # Interpolation linéaire pour les valeurs continues
        df["temp"]     = df["temp"].interpolate(method="linear", limit_direction="both")
        df["humidity"] = df["humidity"].interpolate(method="linear", limit_direction="both")

        # Pour holiday et special_day : ffill/bfill (valeurs binaires)
        df["holiday"]     = df["holiday"].ffill().bfill().astype("int8")
        df["special_day"] = df["special_day"].ffill().bfill().astype("int8")

        nan_apres_interp = df[["temp", "humidity", "holiday", "special_day"]].isna().sum().to_dict()
        logger.info(f"[Station {station_id}] Interpolation OK, NaN résiduels={nan_apres_interp}")
        log["étapes"]["interpolation"] = {"NaN_résiduels": nan_apres_interp}

    except Exception as e:
        msg = f"Erreur interpolation : {e}"
        logger.error(f"[Station {station_id}] {msg}")
        log["message"] = msg
        return pd.DataFrame(), log

    # ------------------------------------------------------------------
    # 5. Merge avec SM_df : moyennes saisonnières
    #    Clés : hour, weekday, holiday, special_day
    # ------------------------------------------------------------------
    try:
        sm_station = SM_df[SM_df["station_id"] == station_id].copy()

        if sm_station.empty:
            logger.warning(f"[Station {station_id}] Aucune moyenne saisonnière dans SM_df — colonnes SM absentes")
            log["étapes"]["merge_SM"] = {"statut": "ignoré — SM_df vide pour cette station"}
        else:
            # Forcer les types de clés pour éviter mismatch (cf. bug connu)
            for col in ["hour", "weekday", "holiday", "special_day"]:
                df[col]          = df[col].astype("int64")
                sm_station[col]  = sm_station[col].astype("int64")

            df = df.merge(
                sm_station.drop(columns=["station_id"]),
                on=["hour", "weekday", "holiday", "special_day"],
                how="left"
            )
            logger.info(f"[Station {station_id}] Merge SM_df OK")
            log["étapes"]["merge_SM"] = {"statut": "ok"}

    except Exception as e:
        msg = f"Erreur merge SM_df : {e}"
        logger.error(f"[Station {station_id}] {msg}")
        log["message"] = msg
        return pd.DataFrame(), log

    # ------------------------------------------------------------------
    # 6. Vérification de complétude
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
    