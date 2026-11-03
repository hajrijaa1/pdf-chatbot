"""
experiment_log.py - svako pitanje se upisuje kao jedan red u CSV.
Iz ovog sirovog zapisa se poslije računaju sve tabele i prosjeci.
CSV se otvara u Excelu bez problema sa č, ć, š, đ, ž (utf-8-sig).
"""
import csv
import os
from datetime import datetime

LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rezultati")
LOG_FILE = os.path.join(LOG_DIR, "log_eksperimenta.csv")

COLUMNS = [
    "timestamp", "model", "model_server", "uslov", "ponavljanje",
    "question_id", "domena", "kategorija", "ima_odgovor", "question", "referentni_odgovor",
    # konfiguracija sistema
    "pretraga", "embedder", "chunk_size", "overlap", "top_k", "temperature", "max_tokens", "strip_repeated",
    # retrieval
    "n_chunks_retrieved", "retrieved_sources", "retrieved_pages", "retrieval_hit", "retrieved_context",
    # generisanje
    "raw_answer", "final_answer", "empty_after_cleaning",
    "finish_reason", "prompt_tokens", "completion_tokens", "tokens_per_s",
    # performanse
    "response_time", "cpu_sys_avg", "cpu_sys_peak", "cpu_lm_avg", "cpu_lm_peak",
    "ram_lm_start_mb", "ram_lm_peak_mb", "ram_lm_delta_mb",
    "ram_sys_start_mb", "ram_sys_peak_mb", "ram_app_start_mb", "ram_app_peak_mb", "lm_procs",
    "disk_read_mb", "disk_write_mb", "net_sent_kb", "net_recv_kb",
    "gpu_util_avg", "gpu_util_peak", "gpu_mem_start_mb", "gpu_mem_peak_mb",
    # ocjenjivanje (popunjava se ručno, skala 0-2)
    "ocjena_tacnost", "ocjena_potkrijepljenost", "ocjena_relevantnost", "ocjena_potpunost", "napomena",
]


def log_row(row: dict, path: str = None):
    path = path or LOG_FILE
    os.makedirs(os.path.dirname(path), exist_ok=True)
    new_file = not os.path.exists(path)
    if not new_file:
        with open(path, encoding="utf-8-sig", newline="") as f:
            header = next(csv.reader(f), [])
        if header != COLUMNS:
            raise SystemExit(
                f"\nCSV '{path}' ima stari raspored kolona (nastao prije izmjene mjerenja).\n"
                "Premjesti taj folder u rezultati_stari i pokreni ponovo, da se ne pomiješaju kolone.")
    row = dict(row)
    row.setdefault("timestamp", datetime.now().isoformat(timespec="seconds"))
    with open(path, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        if new_file:
            w.writeheader()
        w.writerow(row)