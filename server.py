

import flwr as fl
import numpy as np
from flwr.common import parameters_to_ndarrays, ndarrays_to_parameters
from utils import compute_score, compute_adaptive_threshold
from logger import init_log, log_round
from config import NUM_ROUNDS, NUM_CLIENTS
from client import client_fn

class AdaptiveThresholdStrategy(fl.server.strategy.FedAvg):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        init_log()

    def aggregate_fit(self, rnd, results, failures):
        if not results:
            return None, {}

        scores = []
        client_data = []

        for _, fit_res in results:
            loss = fit_res.metrics["val_loss"]
            divergence = fit_res.metrics["divergence"]

            score = compute_score(loss, divergence)
            scores.append(score)

            client_data.append({
                "params": parameters_to_ndarrays(fit_res.parameters),
                "num_examples": fit_res.num_examples,
                "score": score,
                "loss": loss,
                "divergence": divergence
            })

        threshold = compute_adaptive_threshold(scores)
        avg_score = np.mean(scores)

        print(f"\n========== ROUND {rnd} ==========")
        print(f"Scores: {[round(s, 4) for s in scores]}")
        print(f"Adaptive Threshold: {threshold:.4f}")

        consensus = []
        personalized = []

        for idx, data in enumerate(client_data):
            if data["score"] <= threshold:
                consensus.append(data)
                print(f"Client {idx}: CONSENSUS | Score={data['score']:.4f}")
            else:
                personalized.append(data)
                print(f"Client {idx}: PERSONALIZED | Score={data['score']:.4f}")

        log_round(
            round_num=rnd,
            threshold=threshold,
            avg_score=avg_score,
            num_consensus=len(consensus),
            num_personalized=len(personalized)
        )

        if len(consensus) == 0:
            return None, {}

        total_examples = sum(c["num_examples"] for c in consensus)
        aggregated = []

        for layer_idx in range(len(consensus[0]["params"])):
            weighted_sum = sum(
                c["params"][layer_idx] * (c["num_examples"] / total_examples)
                for c in consensus
            )
            aggregated.append(weighted_sum)

        return ndarrays_to_parameters(aggregated), {}

def main():
    strategy = AdaptiveThresholdStrategy(
        fraction_fit=1.0,
        min_fit_clients=NUM_CLIENTS,
        min_available_clients=NUM_CLIENTS
    )

    fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=NUM_CLIENTS,
        config=fl.server.ServerConfig(num_rounds=NUM_ROUNDS),
        strategy=strategy,
    )

if __name__ == "__main__":
    main()