# plot_results.py

import os
import pandas as pd
import matplotlib.pyplot as plt

LOG_FILE = "logs/training_logs.csv"
GRAPH_DIR = "graphs"

os.makedirs(GRAPH_DIR, exist_ok=True)

df = pd.read_csv(LOG_FILE)

# Graph 1: Threshold vs Round
plt.figure(figsize=(8, 5))
plt.plot(df["round"], df["threshold"], marker="o")
plt.xlabel("Communication Round")
plt.ylabel("Adaptive Threshold")
plt.title("Adaptive Threshold Across Communication Rounds")
plt.grid(True)
plt.savefig(f"{GRAPH_DIR}/threshold_vs_round.png")
plt.close()

# Graph 2: Consensus vs Personalized Clients
plt.figure(figsize=(8, 5))
plt.plot(df["round"], df["num_consensus"], marker="o", label="Consensus Clients")
plt.plot(df["round"], df["num_personalized"], marker="s", label="Personalized Clients")
plt.xlabel("Communication Round")
plt.ylabel("Number of Clients")
plt.title("Consensus vs Personalized Clients per Round")
plt.legend()
plt.grid(True)
plt.savefig(f"{GRAPH_DIR}/client_routing.png")
plt.close()

# Graph 3: Average Risk Score
plt.figure(figsize=(8, 5))
plt.plot(df["round"], df["avg_score"], marker="o")
plt.xlabel("Communication Round")
plt.ylabel("Average Risk Score")
plt.title("Average Client Risk Score Across Rounds")
plt.grid(True)
plt.savefig(f"{GRAPH_DIR}/avg_score.png")
plt.close()

# Graph 4: Threshold vs Avg Score
plt.figure(figsize=(8, 5))
plt.plot(df["round"], df["threshold"], marker="o", label="Threshold")
plt.plot(df["round"], df["avg_score"], marker="s", label="Avg Risk Score")
plt.xlabel("Communication Round")
plt.ylabel("Value")
plt.title("Adaptive Threshold vs Average Risk Score")
plt.legend()
plt.grid(True)
plt.savefig(f"{GRAPH_DIR}/threshold_vs_score.png")
plt.close()

print("Graphs generated successfully in 'graphs/' folder")