"""
metrics.py - mjerenje performansi TOKOM generisanja odgovora.

Šta se mjeri (sve u periodu dok LM Studio generiše odgovor):
  - response_time          : trajanje poziva modela (s)
  - cpu_sys_avg / _peak    : opterećenje CPU-a cijelog sistema (%)
  - cpu_lm_avg / _peak     : opterećenje CPU-a procesa LM Studio (% cijelog procesora)
  - ram_lm_start_mb        : RAM (RSS) koji LM Studio zauzima PRIJE upita (model već učitan)
  - ram_lm_peak_mb         : vršni RAM (RSS) LM Studija tokom generisanja
  - ram_lm_delta_mb        : peak - start (dodatni RAM tokom generisanja)
  - ram_sys_start_mb / ram_sys_peak_mb : ukupno zauzeće RAM-a sistema (Windows: ukupno minus dostupno)
  - ram_app_start_mb / ram_app_peak_mb : RAM (RSS) procesa same aplikacije (Python: embedding model, indeks, BM25)

Sve vrijednosti RAM-a su RSS (resident set size, fizička memorija trenutno u RAM-u), uzorkovane
svakih 0,2 s tokom jednog upita; peak je maksimum uzoraka, a ne razlika dvije tačke.
  - lm_procs               : broj pronađenih LM Studio procesa (0 = nešto nije u redu!)
  - disk_read_mb / disk_write_mb : podaci pročitani/upisani na disk (cijeli sistem) tokom upita
  - net_sent_kb / net_recv_kb    : mrežni saobraćaj fizičkih adaptera (cijeli sistem, bez loopback-a) tokom upita
  - gpu_util_avg / _peak   : opterećenje NVIDIA GPU-a (%), preko nvidia-smi (prazno ako nvidia-smi ne postoji)
  - gpu_mem_start_mb / gpu_mem_peak_mb : zauzeće GPU memorije (VRAM)

VAŽNO: model prije mjerenja MORA biti učitan u LM Studiju (uradi jedno
"zagrijavajuće" pitanje koje ne bilježiš), inače ram_lm_start_mb neće
sadržavati model.
"""
import os
import shutil
import subprocess
import threading
import time

import psutil

# Dijelovi imena/putanje procesa po kojima prepoznajemo LM Studio.
# Ako ih skripta check_lmstudio.py ne nađe, dodaj ovdje tačno ime iz Task Managera.
LM_KEYWORDS = ("lm studio", "lm-studio", "lmstudio", ".lmstudio")

MB = 1024 * 1024
NVIDIA_SMI = shutil.which("nvidia-smi")


def _gpu_read():
    """(opterećenje %, memorija MB) prve NVIDIA kartice ili None ako nvidia-smi nije dostupan."""
    if not NVIDIA_SMI:
        return None
    try:
        out = subprocess.run(
            [NVIDIA_SMI, "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits", "-i", "0"],
            capture_output=True, text=True, timeout=3,
        ).stdout.strip().splitlines()[0]
        util, mem = [float(x) for x in out.split(",")]
        return util, mem
    except Exception:
        return None


def _net_totals():
    """Ukupno poslato/primljeno (bajti) preko svih adaptera osim loopback-a."""
    sent = recv = 0
    try:
        for name, c in psutil.net_io_counters(pernic=True).items():
            if "loopback" in name.lower() or name.lower() in ("lo", "lo0"):
                continue
            sent += c.bytes_sent
            recv += c.bytes_recv
    except Exception:
        pass
    return sent, recv


def _disk_totals():
    try:
        c = psutil.disk_io_counters()
        return c.read_bytes, c.write_bytes
    except Exception:
        return 0, 0


class MetricsTracker:
    def __init__(self, interval: float = 0.2, rescan_every: int = 10, keywords=LM_KEYWORDS):
        self.interval = interval
        self.rescan_every = rescan_every
        self.keywords = tuple(k.lower() for k in keywords)
        self.n_cores = psutil.cpu_count() or 1

        self._procs = {}
        self._stop_evt = threading.Event()
        self._thread = None
        self._t0 = None

        self._cpu_sys = []
        self._cpu_lm = []
        self._rss_lm = []
        self._ram_sys = []
        self._app = psutil.Process(os.getpid())
        self._rss_app = []
        self._rss_app_start = 0.0
        self._gpu_util = []
        self._gpu_mem = []
        self._gpu_thread = None

    # ---------- pronalazak LM Studio procesa ----------
    def _scan(self) -> dict:
        found = {}
        for p in psutil.process_iter(["pid", "name", "exe"]):
            try:
                hay = ((p.info.get("name") or "") + " " + (p.info.get("exe") or "")).lower()
                if any(k in hay for k in self.keywords):
                    found[p.pid] = p
                    for c in p.children(recursive=True):
                        found[c.pid] = c
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue
        return found

    def _refresh_procs(self):
        new = self._scan()
        for pid, p in new.items():
            if pid not in self._procs:
                try:
                    p.cpu_percent(None)  # "priming" poziv
                except Exception:
                    pass
                self._procs[pid] = p
        # ukloni procese koji više ne postoje
        for pid in list(self._procs):
            if pid not in new and not psutil.pid_exists(pid):
                del self._procs[pid]

    # ---------- jedno uzorkovanje ----------
    def _sample(self):
        cpu_sys = psutil.cpu_percent(interval=None)  # od prethodnog poziva
        ram_sys = psutil.virtual_memory().used / MB
        try:
            self._rss_app.append(self._app.memory_info().rss / MB)
        except Exception:
            pass

        rss = 0.0
        cpu = 0.0
        for p in list(self._procs.values()):
            try:
                rss += p.memory_info().rss
                cpu += p.cpu_percent(interval=None)
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue
        # cpu_percent po procesu može preći 100 (više jezgri) -> normalizuj na cijeli CPU
        cpu_lm = cpu / self.n_cores
        return cpu_sys, cpu_lm, rss / MB, ram_sys

    def _loop(self):
        tick = 0
        while not self._stop_evt.wait(self.interval):
            tick += 1
            if tick % self.rescan_every == 0:
                self._refresh_procs()
            cpu_sys, cpu_lm, rss_lm, ram_sys = self._sample()
            self._cpu_sys.append(cpu_sys)
            self._cpu_lm.append(cpu_lm)
            self._rss_lm.append(rss_lm)
            self._ram_sys.append(ram_sys)

    def _gpu_loop(self):
        while not self._stop_evt.is_set():
            g = _gpu_read()
            if g:
                self._gpu_util.append(g[0])
                self._gpu_mem.append(g[1])
            self._stop_evt.wait(0.5)

    # ---------- javni API ----------
    def start(self):
        self._refresh_procs()
        psutil.cpu_percent(interval=None)  # priming
        for p in self._procs.values():
            try:
                p.cpu_percent(None)
            except Exception:
                pass

        # početno stanje (prije generisanja)
        self._rss_start = sum(
            self._safe_rss(p) for p in self._procs.values()
        ) / MB
        self._ram_sys_start = psutil.virtual_memory().used / MB
        try:
            self._rss_app_start = self._app.memory_info().rss / MB
        except Exception:
            self._rss_app_start = 0.0

        self._cpu_sys, self._cpu_lm, self._rss_lm, self._ram_sys = [], [], [], []
        self._rss_app = []
        self._gpu_util, self._gpu_mem = [], []
        g0 = _gpu_read()
        self._gpu_mem_start = g0[1] if g0 else None
        self._disk0 = _disk_totals()
        self._net0 = _net_totals()
        self._stop_evt.clear()
        self._t0 = time.time()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        if NVIDIA_SMI:
            self._gpu_thread = threading.Thread(target=self._gpu_loop, daemon=True)
            self._gpu_thread.start()

    @staticmethod
    def _safe_rss(p) -> float:
        try:
            return p.memory_info().rss
        except Exception:
            return 0.0

    def stop(self) -> dict:
        elapsed = time.time() - self._t0
        self._stop_evt.set()
        if self._thread:
            self._thread.join(timeout=2)
        if self._gpu_thread:
            self._gpu_thread.join(timeout=4)
            self._gpu_thread = None

        # jedan završni uzorak da kratki odgovori (<0.2 s) ne ostanu bez podataka
        cpu_sys, cpu_lm, rss_lm, ram_sys = self._sample()
        self._cpu_sys.append(cpu_sys)
        self._cpu_lm.append(cpu_lm)
        self._rss_lm.append(rss_lm)
        self._ram_sys.append(ram_sys)

        def avg(x):
            return round(sum(x) / len(x), 2) if x else 0.0

        rss_peak = max(self._rss_lm) if self._rss_lm else 0.0
        d1 = _disk_totals()
        n1 = _net_totals()
        gpu = {"gpu_util_avg": "", "gpu_util_peak": "", "gpu_mem_start_mb": "", "gpu_mem_peak_mb": ""}
        if self._gpu_util:
            gpu = {"gpu_util_avg": avg(self._gpu_util), "gpu_util_peak": round(max(self._gpu_util), 1),
                   "gpu_mem_start_mb": round(self._gpu_mem_start, 1) if self._gpu_mem_start is not None else "",
                   "gpu_mem_peak_mb": round(max(self._gpu_mem), 1)}
        return {
            "response_time": round(elapsed, 3),
            "cpu_sys_avg": avg(self._cpu_sys),
            "cpu_sys_peak": round(max(self._cpu_sys), 2),
            "cpu_lm_avg": avg(self._cpu_lm),
            "cpu_lm_peak": round(max(self._cpu_lm), 2),
            "ram_lm_start_mb": round(self._rss_start, 1),
            "ram_lm_peak_mb": round(rss_peak, 1),
            "ram_lm_delta_mb": round(rss_peak - self._rss_start, 1),
            "ram_sys_start_mb": round(self._ram_sys_start, 1),
            "ram_sys_peak_mb": round(max(self._ram_sys), 1),
            "ram_app_start_mb": round(self._rss_app_start, 1),
            "ram_app_peak_mb": round(max(self._rss_app), 1) if self._rss_app else "",
            "lm_procs": len(self._procs),
            "disk_read_mb": round((d1[0] - self._disk0[0]) / MB, 2),
            "disk_write_mb": round((d1[1] - self._disk0[1]) / MB, 2),
            "net_sent_kb": round((n1[0] - self._net0[0]) / 1024, 1),
            "net_recv_kb": round((n1[1] - self._net0[1]) / 1024, 1),
            **gpu,
            "samples": len(self._cpu_sys),
        }