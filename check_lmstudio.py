"""
check_lmstudio.py - pokreni PRIJE testiranja, sa učitanim modelom u LM Studiju:
    python check_lmstudio.py

Ispisuje procese koje metrics.py smatra "LM Studiom" i njihov RAM.
Ako je ukupno malo (npr. < 1000 MB) dok je 7B model učitan, ili je broj
procesa 0, dodaj tačno ime procesa iz Task Managera u LM_KEYWORDS (metrics.py).
"""
import psutil
from metrics import MetricsTracker, MB

t = MetricsTracker()
procs = t._scan()

if not procs:
    print("NIJEDAN LM Studio proces nije pronađen.")
    print("Procesi sa najvećim RAM-om na računaru (da vidiš kako se zove):")
    allp = []
    for p in psutil.process_iter(["pid", "name"]):
        try:
            allp.append((p.memory_info().rss / MB, p.info["pid"], p.info["name"]))
        except Exception:
            pass
    for rss, pid, name in sorted(allp, reverse=True)[:12]:
        print(f"  {rss:9.1f} MB  pid={pid}  {name}")
else:
    total = 0.0
    for pid, p in procs.items():
        try:
            rss = p.memory_info().rss / MB
            total += rss
            print(f"  {rss:9.1f} MB  pid={pid}  {p.name()}")
        except Exception:
            pass
    print(f"\nUKUPNO LM Studio: {total:.1f} MB u {len(procs)} procesa")
    print("Uporedi ovaj broj sa Task Managerom (Details/Detalji kartica).")
