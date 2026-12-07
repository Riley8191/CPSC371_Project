import json
import os
import numpy as np
from train_pvp_bot import play_pvp_match


def evaluate_pool_elo(
    pool_path: str = "pvp_bot_pool.json",
    output_path: str | None = None,
    games_per_pair: int = 10,
    k_factor: float = 24.0,
    initial_elo: float = 1200.0,
    base_seed: int = 5000,
) -> list[dict]:
    if not os.path.exists(pool_path):
        raise FileNotFoundError(f"Pool file not found: {pool_path}")

    with open(pool_path, "r", encoding="utf-8") as f:
        bot_entries = json.load(f)

    if not isinstance(bot_entries, list) or len(bot_entries) == 0:
        raise ValueError(f"No bot entries found in {pool_path}")

    n = len(bot_entries)
    elos = np.full(n, initial_elo, dtype=np.float64)
    wins = np.zeros(n, dtype=int)
    losses = np.zeros(n, dtype=int)
    draws = np.zeros(n, dtype=int)
    weights_list = [np.asarray(entry["weights"], dtype=np.float32) for entry in bot_entries]

    match_num = 0
    for i in range(n):
        for j in range(i + 1, n):
            for g in range(games_per_pair):
                seed = base_seed + match_num
                match_num += 1

                if g % 2 == 0:
                    res = play_pvp_match(weights_list[i], weights_list[j], seed=seed)
                    winner = res["winner"]
                    score_i = 1.0 if winner == "A" else (0.0 if winner == "B" else 0.5)
                else:
                    res = play_pvp_match(weights_list[j], weights_list[i], seed=seed)
                    winner = res["winner"]
                    score_i = 1.0 if winner == "B" else (0.0 if winner == "A" else 0.5)

                score_j = 1.0 - score_i
                if score_i == 1.0:
                    wins[i] += 1
                    losses[j] += 1
                elif score_i == 0.0:
                    losses[i] += 1
                    wins[j] += 1
                else:
                    draws[i] += 1
                    draws[j] += 1

                expected_i = 1.0 / (1.0 + 10.0 ** ((elos[j] - elos[i]) / 400.0))
                expected_j = 1.0 - expected_i

                elos[i] += k_factor * (score_i - expected_i)
                elos[j] += k_factor * (score_j - expected_j)

    ranked = []
    for idx, entry in enumerate(bot_entries):
        updated = dict(entry)
        updated["elo"] = round(float(elos[idx]), 1)
        updated["wins"] = int(wins[idx])
        updated["losses"] = int(losses[idx])
        updated["draws"] = int(draws[idx])
        updated["weights"] = weights_list[idx].tolist()
        ranked.append(updated)

    ranked.sort(key=lambda item: item["elo"], reverse=True)

    save_to = pool_path if output_path is None else output_path
    with open(save_to, "w", encoding="utf-8") as f:
        json.dump(ranked, f, indent=2)

    print(f"\nSaved rankings to {save_to}")
    return ranked


if __name__ == "__main__":
    evaluate_pool_elo(games_per_pair=10)