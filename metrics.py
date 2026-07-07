import time
import psutil
import os

class MetricsTracker:
    def __init__(self):
        self.process = psutil.Process(os.getpid())
        self.start_time = None
        self.start_cpu = None
        self.start_ram = None

    def start(self):
        self.start_time = time.time()
        self.start_cpu = psutil.cpu_percent(interval=None)
        self.start_ram = self.process.memory_info().rss / (1024 * 1024)  # MB

    def stop(self):
        end_time = time.time()
        end_cpu = psutil.cpu_percent(interval=0.5)
        end_ram = self.process.memory_info().rss / (1024 * 1024)  # MB

        return {
            "response_time": round(end_time - self.start_time, 3),
            "cpu_usage": end_cpu,
            "ram_usage": round(end_ram - self.start_ram, 2)
        }
        



