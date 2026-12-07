import json
import os
import time
import numpy as np
from tetris import Tetris, compute_attack, make_shared_bag_provider
from train_bot_state import choose_best_placement, execute_placement


def play_pvp_match(
    weights_a: np.ndarray,
    weights_b: np.ndarray,
    seed: int = 0,
    gravity_speed: int = 1000,
    lock_delay: int = 1,
    garbage_delay_ticks: int = 20,
    max_ticks: int = 10000,
):
    bag_factory = make_shared_bag_provider(seed=seed)
    prov_a = bag_factory()
    prov_b = bag_factory()

    stats = {
        "A": {"attack_sent": 0, "ticks": 0},
        "B": {"attack_sent": 0, "ticks": 0},
    }
    bots = {}

    def make_callback(attacker_tag, defender_tag):
        def on_clear(lines, t_spin, perfect_clear):
            atk = compute_attack(lines, is_t_spin=t_spin, is_perfect_clear=perfect_clear)
            attacker = bots.get(attacker_tag)
            defender = bots.get(defender_tag)
            if attacker is not None and defender is not None and atk > 0:
                sent = attacker.cancel_or_send_garbage(atk, opponent=defender)
                stats[attacker_tag]["attack_sent"] += int(sent)

        return on_clear

    bots["A"] = Tetris(
        gravity_speed=gravity_speed,
        lock_delay=lock_delay,
        garbage_delay_ticks=garbage_delay_ticks,
        on_lines_cleared=make_callback("A", "B"),
        bag_provider=prov_a,
    )
    bots["B"] = Tetris(
        gravity_speed=gravity_speed,
        lock_delay=lock_delay,
        garbage_delay_ticks=garbage_delay_ticks,
        on_lines_cleared=make_callback("B", "A"),
        bag_provider=prov_b,
    )

    a, b = bots["A"], bots["B"]
    last_piece_a = None
    last_piece_b = None
    target_a = None
    target_b = None

    ticks = 0
    while not a.gameover and not b.gameover and ticks < max_ticks:
        ticks += 1

        if not a.gameover:
            sig_a = (a.current_piece, a.cleared_lines, a.garbage_received)
            if sig_a != last_piece_a or target_a is None:
                target_a = choose_best_placement(a, weights_a)
                last_piece_a = sig_a

            if target_a is None:
                a.step(5)
            else:
                rot, tx = target_a
                if a.current_rotation != rot:
                    a.step(2)
                elif a.current_pivot["x"] < tx:
                    a.step(1)
                elif a.current_pivot["x"] > tx:
                    a.step(0)
                else:
                    a.step(5)
                    target_a = None

        if a.gameover or b.gameover:
            break

        if not b.gameover:
            sig_b = (b.current_piece, b.cleared_lines, b.garbage_received)
            if sig_b != last_piece_b or target_b is None:
                target_b = choose_best_placement(b, weights_b)
                last_piece_b = sig_b

            if target_b is None:
                b.step(5)
            else:
                rot, tx = target_b
                if b.current_rotation != rot:
                    b.step(2)
                elif b.current_pivot["x"] < tx:
                    b.step(1)
                elif b.current_pivot["x"] > tx:
                    b.step(0)
                else:
                    b.step(5)
                    target_b = None

    if a.gameover and not b.gameover:
        winner = "B"
    elif b.gameover and not a.gameover:
        winner = "A"
    else:
        net_a = stats["A"]["attack_sent"] - b.garbage_received
        net_b = stats["B"]["attack_sent"] - a.garbage_received
        if net_a > net_b:
            winner = "A"
        elif net_b > net_a:
            winner = "B"
        else:
            winner = "DRAW"

    return {
        "winner": winner,
        "ticks": ticks,
        "A": {
            "attack_sent": stats["A"]["attack_sent"],
            "garbage_received": b.garbage_received,
            "lines": a.cleared_lines,
        },
        "B": {
            "attack_sent": stats["B"]["attack_sent"],
            "garbage_received": a.garbage_received,
            "lines": b.cleared_lines,
        },
    }


def pvp_fitness_for_side(res: dict, side: str) -> float:
    opp = "B" if side == "A" else "A"
    win_bonus = 100.0 if res["winner"] == side else (-40.0 if res["winner"] == opp else 0.0)
    net_attack = res[side]["attack_sent"] - res[opp]["attack_sent"]
    survival = res["ticks"] * 0.03
    return win_bonus + net_attack * 4.0 + survival


def evaluate_pvp_candidate(weights: np.ndarray, opponents: list[np.ndarray], gen_seed: int = 0):
    total_fit = 0.0
    wins = 0
    games = 0

    for idx, opp_w in enumerate(opponents):
        res1 = play_pvp_match(weights, opp_w, seed=gen_seed * 100 + idx * 2)
        total_fit += pvp_fitness_for_side(res1, "A")
        if res1["winner"] == "A":
            wins += 1
        games += 1

        res2 = play_pvp_match(opp_w, weights, seed=gen_seed * 100 + idx * 2 + 1)
        total_fit += pvp_fitness_for_side(res2, "B")
        if res2["winner"] == "B":
            wins += 1
        games += 1

    return total_fit / max(games, 1), wins / max(games, 1)


def rank_bots_elo(bot_entries: list[dict], games_per_pair: int = 2, k_factor: float = 24.0, base_seed: int = 1000):
    n = len(bot_entries)
    elos = np.full(n, 1200.0, dtype=np.float64)
    wins = np.zeros(n, dtype=int)
    losses = np.zeros(n, dtype=int)
    draws = np.zeros(n, dtype=int)

    weights_list = [np.asarray(b["weights"], dtype=np.float32) for b in bot_entries]

    match_idx = 0
    for i in range(n):
        for j in range(i + 1, n):
            for g in range(games_per_pair):
                seed = base_seed + match_idx
                match_idx += 1
                if g % 2 == 0:
                    res = play_pvp_match(weights_list[i], weights_list[j], seed=seed)
                    w = res["winner"]
                    score_i = 1.0 if w == "A" else (0.0 if w == "B" else 0.5)
                else:
                    res = play_pvp_match(weights_list[j], weights_list[i], seed=seed)
                    w = res["winner"]
                    score_i = 1.0 if w == "B" else (0.0 if w == "A" else 0.5)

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

                exp_i = 1.0 / (1.0 + 10.0 ** ((elos[j] - elos[i]) / 400.0))
                exp_j = 1.0 - exp_i

                elos[i] += k_factor * (score_i - exp_i)
                elos[j] += k_factor * (score_j - exp_j)

    ranked = []
    for idx, entry in enumerate(bot_entries):
        ranked.append({
            "name": entry["name"],
            "elo": round(float(elos[idx]), 1),
            "wins": int(wins[idx]),
            "losses": int(losses[idx]),
            "draws": int(draws[idx]),
            "weights": weights_list[idx].tolist(),
        })

    ranked.sort(key=lambda x: x["elo"], reverse=True)
    return ranked


def load_initial_opponents(fallback_weights: np.ndarray) -> list[np.ndarray]:
    opponents = [fallback_weights.copy()]
    if os.path.exists("bot_weights.json"):
        with open("bot_weights.json", "r") as f:
            data = json.load(f)
        if "weights" in data:
            opponents.append(np.array(data["weights"], dtype=np.float32))
    if os.path.exists("pvp_bot_pool.json"):
        with open("pvp_bot_pool.json", "r") as f:
            pool = json.load(f)
        for item in pool[-4:]:
            opponents.append(np.array(item["weights"], dtype=np.float32))
    return opponents


def load_pool_from_disk(fallback_weights: np.ndarray, path: str = "pvp_bot_pool.json") -> list[dict]:
    pool = []
    seen_names = set()

    if os.path.exists(path):
        with open(path, "r") as f:
            data = json.load(f)
        if isinstance(data, list):
            for idx, item in enumerate(data):
                if "weights" not in item:
                    continue
                name = str(item.get("name") or f"saved_bot_{idx:02d}")
                if name in seen_names:
                    name = f"{name}_{idx}"
                seen_names.add(name)
                pool.append({
                    "name": name,
                    "weights": np.asarray(item["weights"], dtype=np.float32).tolist(),
                })

    if len(seen_names)==0:
        pool.insert(0, {"name": "fallback", "weights": fallback_weights.tolist()})

    return pool


def select_sparring_opponents(base_prior: np.ndarray, pool: list[dict], max_opponents: int = 5) -> list[np.ndarray]:
    opponents = [base_prior.copy()]
    if len(pool) > 1:
        recent = [np.asarray(entry["weights"], dtype=np.float32) for entry in pool[-(max_opponents - 1):]]
        opponents.extend(recent)
    return opponents[:max_opponents]

def sample_diverse_population(rng: np.random.Generator, pop_size: int, seed_weights: np.ndarray) -> np.ndarray:
    dim = seed_weights.size
    pop = []

    n_seed = max(2, pop_size // 4)
    n_archetype = max(2, pop_size // 4)
    n_random = max(2, pop_size - n_seed - n_archetype)

    pop.append(rng.normal(loc=seed_weights, scale=0.35, size=(n_seed, dim)))

    archetypes = np.array([
        [3.5, 0.4, -1.0, -0.2, -0.3, 0.6],   # heavy attacker / well builder
        [1.2, 0.8, -2.0, -0.5, -0.8, 0.1],   # ultra-clean / low-hole survival
        [2.5, 0.2, -0.8, -0.1, -0.2, 0.8],   # high-risk / high-attack
    ], dtype=np.float32)
    arch_choices = archetypes[rng.integers(0, len(archetypes), size=n_archetype)]
    pop.append(arch_choices + rng.normal(0.0, 0.4, size=(n_archetype, dim)))

    low = np.array([0.0, 0.0, -3.0, -1.5, -1.5, -0.5], dtype=np.float32)
    high = np.array([5.0, 2.0, 0.0, 0.2, 0.2, 1.5], dtype=np.float32)
    pop.append(rng.uniform(low=low, high=high, size=(n_random, dim)))

    combined = np.vstack(pop)[:pop_size].astype(np.float32)
    return combined



def train_pvp(
    generations: int = 12,
    pop_size: int = 16,
    elite_frac: float = 0.25,
    mutation_std: float = 0.22,
):
    rng = np.random.default_rng(123)
    base_prior = np.array([2.0, 0.5, -1.2, -0.25, -0.45, 0.3], dtype=np.float32)

    if os.path.exists("bot_weights.json"):
        with open("bot_weights.json", "r") as f:
            loaded = np.array(json.load(f)["weights"], dtype=np.float32)
        if loaded.size == base_prior.size:
            base_prior = loaded

    pool = load_pool_from_disk(base_prior)
    seed_weights = np.asarray(pool[-1]["weights"], dtype=np.float32) if pool else base_prior

    population = sample_diverse_population(rng, pop_size=pop_size, seed_weights=seed_weights)
    n_elite = max(2, int(pop_size * elite_frac))

    low = np.array([0.0, 0.0, -3.0, -1.5, -1.5, -0.5], dtype=np.float32)
    high = np.array([5.0, 2.0, 0.0, 0.2, 0.2, 1.5], dtype=np.float32)

    def is_distinct(w: np.ndarray, pool_list: list[dict], tol: float = 1e-3) -> bool:
        for entry in pool_list:
            existing = np.asarray(entry["weights"], dtype=np.float32)
            if float(np.linalg.norm(w - existing)) < tol:
                return False
        return True

    opponents = select_sparring_opponents(base_prior, pool, max_opponents=5)
    run_tag = int(time.time()) % 10000

    t_start = time.perf_counter()
    for gen in range(1, generations + 1):
        g_start = time.perf_counter()
        fitnesses = np.zeros(pop_size, dtype=np.float32)
        win_rates = np.zeros(pop_size, dtype=np.float32)

        for i in range(pop_size):
            fit, wr = evaluate_pvp_candidate(population[i], opponents, gen_seed=run_tag * 100 + gen)
            fitnesses[i] = fit
            win_rates[i] = wr

        order = np.argsort(fitnesses)[::-1]
        population = population[order]
        fitnesses = fitnesses[order]
        win_rates = win_rates[order]

        champ = population[0].copy()
        if is_distinct(champ, pool):
            pool.append({"name": f"pvp_{run_tag}_g{gen:02d}", "weights": champ.tolist()})
        opponents = select_sparring_opponents(base_prior, pool, max_opponents=5)

        g_time = time.perf_counter() - g_start
        elapsed = time.perf_counter() - t_start
        print(
            f"PvP Gen {gen:02d}/{generations:02d} | "
            f"Best Fit: {fitnesses[0]:6.1f} | "
            f"Win%: {win_rates[0] * 100:5.1f}% | "
            f"Time: {g_time:5.2f}s | "
            f"Elapsed: {elapsed:6.1f}s"
        )

        elites = population[:n_elite]
        next_pop = [elites[0].copy()]
        while len(next_pop) < pop_size:
            p1, p2 = elites[rng.choice(n_elite, size=2, replace=False)]
            mask = rng.random(len(base_prior)) < 0.5
            child = np.where(mask, p1, p2) + rng.normal(0.0, mutation_std, size=len(base_prior)).astype(np.float32)
            next_pop.append(child)
        
        while len(next_pop) < pop_size:
            next_pop.append(rng.uniform(low=low, high=high, size=len(base_prior)).astype(np.float32))

        population = np.stack(next_pop, axis=0)

    leaderboard = rank_bots_elo(pool, games_per_pair=2)
    print("\n=== PvP Elo Leaderboard (All Pool Bots) ===")
    for rank, entry in enumerate(leaderboard, start=1):
        print(
            f"#{rank:02d} {entry['name']:18s} | Elo: {entry['elo']:6.1f} | "
            f"W-L-D: {entry['wins']}-{entry['losses']}-{entry['draws']}"
        )

    with open("pvp_bot_pool.json", "w") as f:
        json.dump(leaderboard, f, indent=2)

    best_bot = leaderboard[0]
    with open("bot_weights.json", "w") as f:
        json.dump(
            {
                "weights": best_bot["weights"],
                "source": best_bot["name"],
                "elo": best_bot["elo"],
            },
            f,
            indent=2,
        )
    print(f"\nUpdated bot_weights.json with top Elo bot: {best_bot['name']} ({best_bot['elo']})")

if __name__ == "__main__":
    train_pvp()