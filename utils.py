# utils.py

import numpy as np
from config import ALPHA, BETA, LAMBDA

def compute_divergence(local_weights, global_weights):
    divergence = 0.0
    for lw, gw in zip(local_weights, global_weights):
        divergence += np.linalg.norm(lw - gw)
    return divergence


def compute_score(loss, divergence):
    return ALPHA * loss + BETA * divergence


def compute_adaptive_threshold(scores):
    mu = np.mean(scores)
    sigma = np.std(scores)
    return mu + LAMBDA * sigma