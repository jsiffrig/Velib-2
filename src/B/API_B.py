import os
import glob
import pandas as pd
import logging
from datetime import datetime, timedelta
import time
import threading
import json
import uvicorn
# from fastapi import FastAPI, HTTPException

# Import de tes briques logiques
# from core_processing import update_aggregation 

# Configuration
DATA_PATH = "C:/Users/Eric/Documents/MLE/Projet Velib/dispo Velib/parquet/test"
RAW_DIR = DATA_PATH
META_DIR = DATA_PATH
HISTORY_DIR = DATA_PATH +"/history"
LOG_DIR = DATA_PATH + "/logs"
#RAW_DIR = "/data/raw"
#HISTORY_DIR = "/data/history"
#META_DIR = "/data"
#LOG_DIR = "/logs/B"

# --- GLOBAL STATE (In-Memory) ---
GLOBAL_STATE = {
    "agg_df": pd.DataFrame(),    # Les 2 dernières semaines
    "info_df": pd.DataFrame(),   # Metadata stations
    "context_df": pd.DataFrame(),# Météo + Calendrier (Passé & Futur)
    "sm_df": pd.DataFrame(),     # Moyennes saisonnières
    "is_ready": False
}
# Un Lock pour éviter les conflits d'écriture sur agg_df
agg_lock = threading.Lock()

# app = FastAPI(title="Velib Preprocessing Engine")

# =========================================================
# INITIALISATION ET CHARGEMENT
# =========================================================

def background_history_update(df_to_save):
    """Thread de mise à jour des parquets individuels."""
    logger.info("Début de la synchronisation disque des stations...")
    try:
        update_stations_history(df_to_save, HISTORY_DIR)
        logger.info("Synchronisation disque terminée avec succès.")
    except Exception as e:
        logger.error(f"Erreur lors de la synchro disque : {e}")

def initial_load():
    """Initialisation complète du Container B au démarrage."""
    start_time = time.time()
    startup_logs = {}
    
    # --- A. Chargement des Métadonnées ---
    logger.info("--- [1/5] Chargement des fichiers Meta ---")
    try:
        GLOBAL_STATE["info_df"] = pd.read_parquet(f"{META_DIR}/info_df.parquet")
        #GLOBAL_STATE["context_df"] = pd.read_parquet(f"{META_DIR}/context_df.parquet")
        #GLOBAL_STATE["sm_df"] = pd.read_parquet(f"{META_DIR}/SM_df.parquet")
        logger.info("Referentiels Meta chargés.")
    except Exception as e:
        logger.error(f"Erreur CRITIQUE Meta : {e}")
        return # On arrête tout si pas de Meta

    # --- B. Reconstruction de l'historique stations ---
    logger.info("--- [2/5] Reconstruction agg_df depuis history/ ---")
    # Appel de la fonction définie précédemment
    agg_df, history_status = get_startup_history(GLOBAL_STATE["info_df"], days=14)
    startup_logs["history_loading"] = history_status

    # --- C. Rattrapage des données brutes (Gap filling) ---
    logger.info("--- [3/5] Catch-up des fichiers RAW ---")
    last_interval = agg_df['interval'].max() if not agg_df.empty else None
    
    # Récupération des données brutes non encore traitées
    raw_catchup_df = get_raw_data_for_catchup(last_interval)
    startup_logs["raw_catchup"] = {"rows_found": len(raw_catchup_df)}
    
    if not raw_catchup_df.empty:
        logger.info(f"Injection de {len(raw_catchup_df)} lignes brutes dans l'agrégation...")
        # Appel de ta fonction update_aggregation
        agg_df, agg_summary = update_aggregation(
            raw_catchup_df, 
            agg_df, 
            GLOBAL_STATE["info_df"]
        )
        startup_logs["aggregation_summary"] = agg_summary
        print(f"DEBUG: Agg_df mis à jour. Nouvelle taille: {len(agg_df)}")
    
    # On stocke en RAM
    GLOBAL_STATE["agg_df"] = agg_df

    # --- D. Lancement de la mise à jour de l'historique en tâche de fond ---
    logger.info("--- [4/5] Lancement Thread : Mise à jour History Station ---")
    # On envoie une copie pour que le thread travaille sur une image figée
    threading.Thread(
        target=background_history_update, 
        args=(agg_df.copy(),), 
        daemon=True,
        name="HistorySyncThread"
    ).start()

    # --- E. Finalisation ---
    duration = round(time.time() - start_time, 2)
    startup_logs["duration_sec"] = duration
    
    # Sauvegarde du log de démarrage
    log_file = os.path.join(LOG_DIR, f"startup_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    with open(log_file, "w") as f:
        json.dump(startup_logs, f, indent=4, default=str)
    
    logger.info(f"--- [5/5] Système PRÊT (Initialisation en {duration}s) ---")
    GLOBAL_STATE["is_ready"] = True
    print(">>> API READY TO SERVE")

# =========================================================
# BOUCLE INCREMENTALE (WATCHER)
# =========================================================

# Option pour supprimer les warnings de downcasting
pd.set_option('future.no_silent_downcasting', True)

def incremental_watcher():
    """Surveille les fichiers minutes avec détection de perte de données."""
    processed_files = set()
    # On initialise le dernier intervalle traité avec celui de l'agg_df chargé au boot
    last_processed_ts = GLOBAL_STATE["agg_df"]["interval"].max() if not GLOBAL_STATE["agg_df"].empty else None
    logger.info("Démarrage du Watcher temps réel...")

    while True:
        try:
            print("incremental_watcher - last_processed_ts : ",last_processed_ts)
            # 1. Liste des fichiers minutes UNIQUEMENT (longueur 30), triés par nom (donc par temps)
            all_files = os.listdir(RAW_DIR)
            minute_files = sorted([f for f in all_files if len(f) == 30 and f.endswith(".parquet")])

            # 2. Sécurité : Est-ce qu'on a raté des fichiers ?
            # Si le premier fichier minute dispo est beaucoup plus récent que notre dernier traité
            if minute_files:
                first_available_name = minute_files[0] # velib_YYYY-MM-DD_HH-MM.parquet
                # Parsing simple du nom pour avoir le temps (index 6 à 22)
                try:
                    first_ts = datetime.strptime(first_available_name[6:22], "%Y-%m-%d_%H-%M")
                    # Si l'écart est > 1h00 (car A garde 60 min de buffer), on a perdu des données
                    if last_processed_ts is None or (first_ts - last_processed_ts).total_seconds() > 3600:
                        logger.warning("⚠️ Trou détecté ! Lancement d'un rattrapage via fichiers journaliers.")
                        raw_catchup = get_raw_data_for_catchup(last_processed_ts)
                        with agg_lock:
                            if not raw_catchup.empty:
                                GLOBAL_STATE["agg_df"], summary = update_aggregation(
                                    raw_catchup, GLOBAL_STATE["agg_df"], GLOBAL_STATE["info_df"]
                                )
                                last_processed_ts = GLOBAL_STATE["agg_df"]["interval"].max()
                except ValueError:
                    print("ValueError")
                    pass
            
            
            # 3. Identifier les fichiers à traiter (ceux qu'on n'a pas encore vus)
            pending_files = [f for f in minute_files if f not in processed_files]
    
            print("pending_files : ",pending_files)
            
            if not pending_files:
                time.sleep(15)
                continue
    
            raw_batch_list = []
            files_to_mark_as_processed = []
    
            # 4. Collecte des données avec arrêt strict au premier fichier non prêt
            for f_name in pending_files:
                f_path = os.path.join(RAW_DIR, f_name)
                
                # Si le fichier est trop petit, il est probablement en cours d'écriture
                # On s'arrête là pour préserver l'ordre chronologique strict
                if os.path.getsize(f_path) < 100: 
                    logger.info(f"Fichier {f_name} non prêt (taille < 100o). Pause du batch.")
                    break 
                    
                try:
                    raw_new = pd.read_parquet(f_path)
                    
                    if not raw_new.empty:
                        raw_batch_list.append(raw_new)
                    
                    # On ne l'ajoute à la liste des validés qu'ici
                    files_to_mark_as_processed.append(f_name)
                    
                except Exception as e:
                    # Si le parquet est illisible (corrompu), on break aussi 
                    # pour ne pas sauter un intervalle. On réessaiera au prochain loop.
                    logger.error(f"Erreur lecture parquet {f_name}: {e}")
                    break
    
            # 5. Traitement du Batch (si on a des données)
            if raw_batch_list:
                # Concaténation de tous les fichiers collectés dans l'ordre
                raw_full_batch = pd.concat(raw_batch_list, ignore_index=True)
                
                logger.info(f"🚀 Traitement d'un batch de {len(files_to_mark_as_processed)} fichiers minutes.")
                print("len(raw_full_batch) = ", len(raw_full_batch))
                
                try:
                    # Un seul appel à update_aggregation pour tout le bloc
                    with agg_lock:
                        GLOBAL_STATE["agg_df"], summary = update_aggregation(
                            raw_full_batch, 
                            GLOBAL_STATE["agg_df"], 
                            GLOBAL_STATE["info_df"]
                        )
                    
                    # Mise à jour du curseur temporel global
                    if not GLOBAL_STATE["agg_df"].empty:
                        last_processed_ts = GLOBAL_STATE["agg_df"]["interval"].max()
                    else:
                        last_processed_ts = None
                    print("last_processed_ts = ",last_processed_ts) 
                    
                    # On marque les fichiers comme traités UNIQUEMENT après succès de l'agrégation
                    for f_name in files_to_mark_as_processed:
                        processed_files.add(f_name)
                        print("processed_file : ",f_name)
                except Exception as e:
                    logger.error(f"Erreur critique lors de l'update_aggregation du batch: {e}")
                    # On ne marque rien comme traité, le batch sera retenté au prochain tour.
                
                time.sleep(15)

        except Exception as e:
            logger.error(f"Erreur Watcher: {e}", exc_info=True) # exc_info donne la ligne de l'erreur
            time.sleep(10)

# =========================================================
# SAUVEGARDE SUR DISQUE ET REDUCTION DE Agg_df
# =========================================================

def maintenance_loop():
    """Boucle de maintenance quotidienne (toutes les 24h)."""
    logger.info("Boucle de maintenance initialisée (Cycle: 24h).")
    
    while True:
        # On attend 24h avant la prochaine exécution
        # Note: Au premier démarrage, on attend 24h ou on peut forcer une exécution
        #time.sleep(86400) 
        time.sleep(1500)
        
        logger.info("Démarrage de la maintenance quotidienne : Sync Station History & Pruning.")
        
        try:
            # 1. Préparation de la copie 
            current_agg = GLOBAL_STATE["agg_df"].copy()
            
            # 2. Travail lourd sur disque 
            try:
                logs = update_stations_history(current_agg, HISTORY_DIR)
                logger.info(f"Sync disque réussie : {logs}")
            except Exception as e:
                logger.error(f"Erreur lors de l'écriture disque (Sync ignorée) : {e}")
        
            # 3. Troncature de la RAM 
            cutoff = pd.Timestamp.now() - pd.Timedelta(weeks=2)
            with agg_lock:
                # On vérifie que agg_df n'est pas vide avant de filtrer
                if not GLOBAL_STATE["agg_df"].empty:
                    # Filtrage en place
                    GLOBAL_STATE["agg_df"] = GLOBAL_STATE["agg_df"][GLOBAL_STATE["agg_df"]["interval"] >= cutoff]
                    logger.info(f"RAM tronquée. Taille actuelle : {len(GLOBAL_STATE['agg_df'])} lignes.")
        
        except Exception as e:
            logger.error(f"Erreur critique dans la boucle de maintenance : {e}", exc_info=True)



# =========================================================
# API ENDPOINTS
# =========================================================

#@app.get("/health")
def health():
    return {"status": "ok", "ready": GLOBAL_STATE["is_ready"], "agg_rows": len(GLOBAL_STATE["agg_df"])}

#@app.get("/x_df/{station_id}")
def get_x_df(station_id: int):
    """
    Construit la matrice de features X_df pour une station.
    Merge : Agg_df (Passé) + Context_df (Météo Futur) + SM_df (Saisonnalité)
    """
    if not GLOBAL_STATE["is_ready"]:
        raise HTTPException(status_code=503, detail="System initializing")

    # 1. Extraction historique récent (RAM)
    history = GLOBAL_STATE["agg_df"][GLOBAL_STATE["agg_df"]["station_id"] == station_id]
    if history.empty:
        raise HTTPException(status_code=404, detail="Station data not found")

    # 2. Merge avec le contexte (Météo/Calendrier)
    # On merge sur 'interval'
    x_df = pd.merge(history, GLOBAL_STATE["context_df"], on="interval", how="left")

    # 3. Merge avec les moyennes saisonnières (SM)
    # Note : SM_df est une table de lookup [hour, weekday, is_holiday, is_special]
    # On merge sur ces colonnes présentes dans context_df
    x_df = pd.merge(x_df, GLOBAL_STATE["sm_df"][GLOBAL_STATE["sm_df"]["station_id"] == station_id], 
                    on=["hour", "weekday", "is_holiday", "is_special"], 
                    how="left")

    # On retourne les records pour le modèle
    return x_df.to_dict(orient="records")

# =========================================================
# LANCEMENT
# =========================================================

#if __name__ == "__main__":
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ContainerB")

# 1. Boot initial (reconstruit l'état propre en RAM)
initial_load()

# 2. Watcher temps réel (Fichiers minutes -> RAM)
# daemon=True pour que le thread s'arrête si le main s'arrête
threading.Thread(target=incremental_watcher, daemon=True, name="Watcher").start()

# 3. Maintenance quotidienne (Sync Disque + Troncature RAM)
threading.Thread(target=maintenance_loop, daemon=True, name="Maintenance").start()

# 4. Serveur API (Point d'entrée pour les modèles ML)
logger.info(f"Lancement de l'API sur le port 8000...")
#uvicorn.run(app, host="0.0.0.0", port=8000)