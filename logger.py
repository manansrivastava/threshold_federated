# logger.py

import csv
import os

LOG_DIR = "logs"
LOG_FILE = os.path.join(LOG_DIR, "training_logs.csv")

def init_log():
    os.makedirs(LOG_DIR, exist_ok=True)
    with open(LOG_FILE, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "round",
            "threshold",
            "avg_score",
            "num_consensus",
            "num_personalized"
        ])

def log_round(round_num, threshold, avg_score, num_consensus, num_personalized):
    with open(LOG_FILE, mode="a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            round_num,
            threshold,
            avg_score,
            num_consensus,
            num_personalized
        ])