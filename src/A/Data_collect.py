import requests
import pandas as pd
import time
from datetime import datetime
import os
from pathlib import Path

SOURCE_FOLDER = Path("C:/Users/Eric/Documents/MLE/Projet Velib/dispo Velib/")
OUTPUT_FOLDER = SOURCE_FOLDER / "parquet"
OUTPUT_FOLDER = OUTPUT_FOLDER / "test"
#OUTPUT_FOLDER = "/data/raw"
#LOG_FOLDER = "/data/logs"
LOG_FOLDER = SOURCE_FOLDER / "logs"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)
os.makedirs(LOG_FOLDER, exist_ok=True)

LOG_FILE = os.path.join(LOG_FOLDER, "collector.log")
METRICS_FILE = os.path.join(LOG_FOLDER, "metrics.log")

previous_state = {}
daily_snapshot_done = False
last_date = None

hourly_stats = {
    "timestamps_valid": 0,
    "rows_added": 0,
    "stations_active": set(),
    "current_hour": None
}


def log_event(msg):
    ts = datetime.now().isoformat()
    with open(LOG_FILE, "a") as f:
        f.write(f"{ts} | {msg}\n")


def log_hourly_metrics():
    if hourly_stats["current_hour"] is None:
        return

    ts = hourly_stats["current_hour"].isoformat()
    line = (
        f"{ts} | "
        f"timestamps_valid={hourly_stats['timestamps_valid']} | "
        f"rows_added={hourly_stats['rows_added']} | "
        f"stations_active={len(hourly_stats['stations_active'])}"
    )

    with open(METRICS_FILE, "a") as f:
        f.write(line + "\n")


def reset_hourly_stats(new_hour):
    hourly_stats["timestamps_valid"] = 0
    hourly_stats["rows_added"] = 0
    hourly_stats["stations_active"] = set()
    hourly_stats["current_hour"] = new_hour



def save_to_parquet(df, date_heure_str):
    """
    Sauvegarde un fichier parquet minute, sans écriture atomique.
    Exemple : velib_2026-03-02_07-10.parquet
    """
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    filepath = os.path.join(OUTPUT_FOLDER, f"velib_{date_heure_str}.parquet")
    df.to_parquet(filepath, index=False)




def consolidate_daily(date_str):
    """
    Concatène tous les fichiers minute du jour dans un fichier journalier unique.
    Supprime les doublons avant de sauvegarder.
    Renvoie un statut textuel pour intégration dans les métriques.
    """
    try:
        prefix = f"velib_{date_str}_"
        minute_files = [
            f for f in os.listdir(OUTPUT_FOLDER)
            if f.startswith(prefix) and f.endswith(".parquet")
        ]

        if not minute_files:
            return f"OK: no minute files to consolidate for {date_str}"

        dfs = []
        for f in minute_files:
            try:
                dfs.append(pd.read_parquet(os.path.join(OUTPUT_FOLDER, f)))
            except Exception as e:
                return f"ERROR: failed to read {f}: {e}"

        df_minutes = pd.concat(dfs, ignore_index=True)

        daily_path = os.path.join(OUTPUT_FOLDER, f"velib_{date_str}.parquet")

        if os.path.exists(daily_path):
            try:
                df_existing = pd.read_parquet(daily_path)
                # Concaténer les données existantes et les nouvelles données
                df_final = pd.concat([df_existing, df_minutes], ignore_index=True)
                # Supprimer les doublons sur les colonnes pertinentes (ex: ["station_id", "timestamp"])
                df_final = df_final.drop_duplicates(subset=["station_id", "timestamp"])
            except Exception as e:
                return f"ERROR: failed to read existing daily file: {e}"
        else:
            df_final = df_minutes

        temp_path = daily_path + ".tmp"

        try:
            df_final.to_parquet(temp_path, index=False)
            os.replace(temp_path, daily_path)
        except Exception as e:
            return f"ERROR: failed to write daily file: {e}"

        # Lister uniquement les fichiers minutes (longueur = 30, format velib_YYYY-MM-DD_HH-MM.parquet)
        minute_files = [
            f for f in os.listdir(OUTPUT_FOLDER)
            if f.startswith("velib_") and f.endswith(".parquet") and len(f) == 30
        ]
        # Fonction pour extraire la date/heure du nom de fichier
        def extract_datetime(filename):
            try:
                date_heure_str = filename[6:22]
                return datetime.strptime(date_heure_str, "%Y-%m-%d_%H-%M")
            except:
                return datetime.min

        # Trier les fichiers du plus récent au plus ancien
        minute_files.sort(key=extract_datetime, reverse=True)

        # Supprimer tous les fichiers sauf les 60 plus récents
        deleted = 0
        for f in minute_files[60:]:
            try:
                os.remove(os.path.join(OUTPUT_FOLDER, f))
                deleted += 1
            except Exception as e:
                return f"ERROR: failed to delete {f}: {e}"

        return f"OK: {deleted} minute files deleted (kept the 60 most recent)."

    except Exception as e:
        return f"ERROR: unexpected exception in consolidate_daily: {e}"





def preprocess(df):
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

    for col in ["station_id", "mechanical", "ebike"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int32")

    yn_cols = [c for c in ["is_renting", "is_returning", "is_installed"] if c in df.columns]

    df["is_OK"] = 1

    if yn_cols:
        for col in yn_cols:
            df[col] = (
                df[col]
                .map({"OUI": 1, "NON": 0})
                .fillna(0)
                .astype("Int8")
            )

        df["is_OK"] = df[yn_cols].prod(axis=1).astype("Int8")
        df = df.drop(columns=yn_cols)

    return df


def api_snapshot_is_uniform(records):
    mech = [r["fields"].get("mechanical") for r in records]
    elec = [r["fields"].get("ebike") for r in records]
    return (len(set(mech)) == 1) and (len(set(elec)) == 1)


while True:
    try:
        now = datetime.now()
        current_hour = now.replace(minute=0, second=0, microsecond=0)
        date_str = now.date().isoformat()
        date_heure_str = now.strftime("%Y-%m-%d_%H-%M")

        # Initialisation
        if hourly_stats["current_hour"] is None:
            reset_hourly_stats(current_hour)

        # Changement d'heure → consolidation + log
        if current_hour != hourly_stats["current_hour"]:

            # Nouveau jour → reset du flag snapshot
            if date_str != last_date:
                daily_snapshot_done = False
                last_date = date_str

            # 1) Consolidation journalière 
            prev_date_str = hourly_stats["current_hour"].date().isoformat()
            consolidation_status = consolidate_daily(prev_date_str)
            hourly_stats["consolidation_status"] = consolidation_status

            # 2) Log des métriques incluant le statut de consolidation
            log_hourly_metrics()

            # 3) Reset des stats
            reset_hourly_stats(current_hour)

        # Appel API
        url = "https://opendata.paris.fr/api/records/1.0/search/?dataset=velib-disponibilite-en-temps-reel&rows=2000"

        try:
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            data = response.json()
        except Exception as e:
            log_event(f"API_ERROR: {e}")
            time.sleep(5)
            continue

        records = data.get("records", [])

        if api_snapshot_is_uniform(records):
            log_event("API_UNIFORM_SNAPSHOT: mechanical/ebike identiques → retry")
            time.sleep(2)
            continue

        now_str = now.isoformat(timespec='seconds')

        # Snapshot journalier complet
        if not daily_snapshot_done:
            snapshot_rows = []
            for r in records:
                f = r["fields"]
                station_id = f.get("stationcode")
                mech, elec = f.get("mechanical"), f.get("ebike")
                renting, returning, installed = f.get("is_renting"), f.get("is_returning"), f.get("is_installed")
                snapshot_rows.append({
                    "station_id": station_id, "mechanical": mech, "ebike": elec,
                    "timestamp": now_str, "is_renting": renting, "is_returning": returning,
                    "is_installed": installed, "is_daily_snapshot": True,
                })
                previous_state[station_id] = (mech, elec, renting, returning, installed)
            df_snapshot = pd.DataFrame(snapshot_rows)
            df_snapshot = preprocess(df_snapshot)
            save_to_parquet(df_snapshot, date_heure_str)
            daily_snapshot_done = True
            log_event(f"DAILY_SNAPSHOT: {len(snapshot_rows)} stations enregistrées")
            print(f"DAILY_SNAPSHOT: {len(snapshot_rows)} stations enregistrées")
        else:
        # log des changements    
            changed_rows = []

            for r in records:
                f = r["fields"]
                station_id = f.get("stationcode")
                mech = f.get("mechanical")
                elec = f.get("ebike")
                renting = f.get("is_renting")
                returning = f.get("is_returning")
                installed = f.get("is_installed")

                previous = previous_state.get(station_id)
                current_state = (mech, elec, renting, returning, installed)

                if previous != current_state:
                    changed_rows.append({
                        "station_id": station_id,
                        "mechanical": mech,
                        "ebike": elec,
                        "timestamp": now_str,
                        "is_renting": renting,
                        "is_returning": returning,
                        "is_installed": installed,
                    })
                    previous_state[station_id] = current_state

            if changed_rows:
                df = pd.DataFrame(changed_rows)
                df = preprocess(df)

                # Sauvegarde minute
                save_to_parquet(df, date_heure_str)

                hourly_stats["timestamps_valid"] += 1
                hourly_stats["rows_added"] += len(df)
                hourly_stats["stations_active"].update(df["station_id"].dropna().tolist())

                print(f"{now_str} - {len(changed_rows)} changements enregistrés")

        time.sleep(60)

    except Exception as e:
        log_event(f"UNEXPECTED_ERROR: {e}")
        time.sleep(10)