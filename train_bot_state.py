import json
import time
import numpy as np
from tetris import (
    I_KICKS,
    LINE_CLEAR_POINTS,
    SHAPES,
    SRS_JLSTZ_KICKS,
    Piece,
    Tetris,
    compute_attack,
)


def compute_well_depth(board: np.ndarray) -> int:
    width, height = board.shape
    has_block = np.any(board, axis=1)
    first_y = np.where(has_block, np.argmax(board, axis=1), height)
    heights = height - first_y

    max_well = 0
    for x in range(width):
        left_h = heights[x - 1] if x > 0 else height
        right_h = heights[x + 1] if x < width - 1 else height
        well = min(left_h, right_h) - heights[x]
        if well > max_well:
            max_well = int(well)
    return max_well


def check_t_spin_corners(board: np.ndarray, pivot: dict, piece: Piece, last_was_rotation: bool) -> bool:
    if piece != Piece.T or not last_was_rotation:
        return False
    width, height = board.shape
    cx = pivot["x"] + 1
    cy = pivot["y"] + 1
    corners = [
        (cx - 1, cy - 1),
        (cx + 1, cy - 1),
        (cx - 1, cy + 1),
        (cx + 1, cy + 1),
    ]
    occupied = sum(
        1
        for x, y in corners
        if x < 0 or x >= width or y < 0 or y >= height or board[x, y]
    )
    return occupied >= 3


def score_clear(lines: int, is_t_spin: bool, is_perfect_clear: bool) -> int:
    base = LINE_CLEAR_POINTS[min(lines, len(LINE_CLEAR_POINTS) - 1)]
    if is_perfect_clear:
        base += 2000
    elif is_t_spin:
        base += [0, 400, 800, 1200][min(lines, 3)]
    return base


def simulate_placements(game: Tetris):
    results = []
    piece = game.current_piece
    num_rotations = (
        1
        if piece == Piece.O
        else (2 if piece in (Piece.I, Piece.S, Piece.Z) else 4)
    )
    seen_keys = set()

    def add_candidate(rot, pivot, last_was_rot):
        key = (rot, pivot["x"], pivot["y"], last_was_rot)
        if key in seen_keys:
            return
        seen_keys.add(key)

        sim_board = game.board.copy()
        for dx, dy in SHAPES[piece][rot]:
            x, y = pivot["x"] + dx, pivot["y"] + dy
            if 0 <= x < game.width and 0 <= y < game.height:
                sim_board[x, y] = True

        t_spin = check_t_spin_corners(sim_board, pivot, piece, last_was_rot)

        full_rows = [y for y in range(game.height) if np.all(sim_board[:, y])]
        lines = len(full_rows)
        if lines > 0:
            remaining = [y for y in range(game.height) if y not in full_rows]
            cleared_board = np.zeros_like(sim_board)
            cleared_board[:, lines:] = sim_board[:, remaining]
            sim_board = cleared_board

        perfect_clear = lines > 0 and bool(np.all(~sim_board))
        attack = compute_attack(lines, is_t_spin=t_spin, is_perfect_clear=perfect_clear)
        points = score_clear(lines, is_t_spin=t_spin, is_perfect_clear=perfect_clear)

        props = game.get_state_properties(sim_board)
        well = float(compute_well_depth(sim_board))

        features = np.array(
            [attack, points / 100.0, props[1], props[2], props[3], well],
            dtype=np.float32,
        )
        results.append((rot, pivot["x"], features, attack, points))

    for rot in range(num_rotations):
        shape = SHAPES[piece][rot]
        min_dx = min(dx for dx, _ in shape)
        max_dx = max(dx for dx, _ in shape)

        for target_x in range(-min_dx, game.width - max_dx):
            pivot = {"x": target_x, "y": 0}
            if game._check_collision(pivot, rot):
                continue
            while not game._check_collision({"x": pivot["x"], "y": pivot["y"] + 1}, rot):
                pivot["y"] += 1
            add_candidate(rot, pivot, last_was_rot=False)

    if piece == Piece.T:
        for pre_rot in range(4):
            shape = SHAPES[piece][pre_rot]
            min_dx = min(dx for dx, _ in shape)
            max_dx = max(dx for dx, _ in shape)
            for tx in range(-min_dx, game.width - max_dx):
                p = {"x": tx, "y": 0}
                if game._check_collision(p, pre_rot):
                    continue
                while not game._check_collision({"x": p["x"], "y": p["y"] + 1}, pre_rot):
                    p["y"] += 1

                for direction in (1, -1):
                    new_rot = (pre_rot + direction) % 4
                    kicks = I_KICKS if piece == Piece.I else SRS_JLSTZ_KICKS.get((pre_rot, new_rot), [(0, 0)])
                    for kx, ky in kicks:
                        k_pivot = {"x": p["x"] + kx, "y": p["y"] + ky}
                        if not game._check_collision(k_pivot, new_rot):
                            while not game._check_collision({"x": k_pivot["x"], "y": k_pivot["y"] + 1}, new_rot):
                                k_pivot["y"] += 1
                            add_candidate(new_rot, k_pivot, last_was_rot=True)
                            break

    return results


def choose_best_placement(game: Tetris, weights: np.ndarray):
    placements = simulate_placements(game)
    if not placements:
        return None
    best_idx = int(np.argmax([float(np.dot(weights, p[2])) for p in placements]))
    rot, target_x, _, _, _ = placements[best_idx]
    return rot, target_x


def execute_placement(game: Tetris, rot: int, target_x: int):
    while game.current_rotation != rot and not game.gameover:
        prev_rot = game.current_rotation
        game.step(2)
        if game.current_rotation == prev_rot:
            break

    while game.current_pivot["x"] != target_x and not game.gameover:
        prev_x = game.current_pivot["x"]
        game.step(1 if target_x > prev_x else 0)
        if game.current_pivot["x"] == prev_x:
            break

    if not game.gameover:
        game.step(5)


def evaluate_weights(weights: np.ndarray, episodes=2, max_pieces=500):
    total_attack = 0.0
    total_score = 0.0
    total_lines = 0.0
    total_pieces = 0

    for _ in range(episodes):
        game = Tetris(gravity_speed=1000, lock_delay=1)
        pieces = 0
        ep_attack = 0.0
        ep_score = 0.0

        while not game.gameover and pieces < max_pieces:
            placements = simulate_placements(game)
            if not placements:
                game.step(5)
                pieces += 1
                continue

            best_idx = int(np.argmax([float(np.dot(weights, p[2])) for p in placements]))
            rot, target_x, _, atk, pts = placements[best_idx]
            ep_attack += atk
            ep_score += pts
            execute_placement(game, rot, target_x)
            pieces += 1

        total_attack += ep_attack
        total_score += ep_score
        total_lines += game.cleared_lines
        total_pieces += pieces

    avg_attack = total_attack / episodes
    avg_score = total_score / episodes
    avg_lines = total_lines / episodes
    avg_pieces = total_pieces / episodes

    objective = avg_attack * 25.0 + avg_score * 0.02 + avg_pieces * 0.1
    return objective, avg_score, avg_attack, avg_lines, total_pieces


def format_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.2f}s"
    mins = int(seconds // 60)
    rem = seconds % 60
    return f"{mins}m {rem:.1f}s"


def train_genetic(
    generations=20,
    pop_size=24,
    elite_frac=0.25,
    mutation_std=0.25,
    episodes_per_eval=2,
    max_pieces=500,
):
    rng = np.random.default_rng(42)
    prior = np.array([2.0, 0.5, -1.2, -0.25, -0.45, 0.3], dtype=np.float32)
    population = rng.normal(loc=prior, scale=0.35, size=(pop_size, len(prior))).astype(np.float32)
    n_elite = max(2, int(pop_size * elite_frac))

    best_weights = population[0].copy()
    best_objective = -1e18
    best_stats = (0.0, 0.0, 0.0)

    train_start = time.perf_counter()
    gen_times = []

    for gen in range(1, generations + 1):
        gen_start = time.perf_counter()
        objectives = np.zeros(pop_size, dtype=np.float32)
        scores_arr = np.zeros(pop_size, dtype=np.float32)
        attacks_arr = np.zeros(pop_size, dtype=np.float32)
        lines_arr = np.zeros(pop_size, dtype=np.float32)
        gen_pieces = 0

        for i in range(pop_size):
            obj, avg_sc, avg_atk, avg_ln, pcs = evaluate_weights(
                population[i], episodes=episodes_per_eval, max_pieces=max_pieces
            )
            objectives[i] = obj
            scores_arr[i] = avg_sc
            attacks_arr[i] = avg_atk
            lines_arr[i] = avg_ln
            gen_pieces += pcs

        ranked_idx = np.argsort(objectives)[::-1]
        population = population[ranked_idx]
        objectives = objectives[ranked_idx]
        scores_arr = scores_arr[ranked_idx]
        attacks_arr = attacks_arr[ranked_idx]
        lines_arr = lines_arr[ranked_idx]

        if float(objectives[0]) > best_objective:
            best_objective = float(objectives[0])
            best_weights = population[0].copy()
            best_stats = (float(scores_arr[0]), float(attacks_arr[0]), float(lines_arr[0]))

        gen_elapsed = time.perf_counter() - gen_start
        gen_times.append(gen_elapsed)
        total_elapsed = time.perf_counter() - train_start
        avg_gen_time = float(np.mean(gen_times))
        eta = avg_gen_time * (generations - gen)
        sps = gen_pieces / max(gen_elapsed, 1e-6)

        print(
            f"Gen {gen:02d}/{generations:02d} | "
            f"Obj: {objectives[0]:7.1f} | "
            f"Score: {scores_arr[0]:7.0f} | "
            f"Atk: {attacks_arr[0]:5.1f} | "
            f"Lines: {lines_arr[0]:5.1f} | "
            f"Time: {gen_elapsed:5.2f}s | "
            f"{sps:5.0f} pcs/s | "
            f"ETA: {format_duration(eta)}"
        )

        elites = population[:n_elite]
        next_pop = [elites[0].copy()]
        while len(next_pop) < pop_size:
            p1, p2 = elites[rng.choice(n_elite, size=2, replace=False)]
            mask = rng.random(len(prior)) < 0.5
            child = np.where(mask, p1, p2) + rng.normal(0.0, mutation_std, size=len(prior)).astype(np.float32)
            next_pop.append(child)
        population = np.stack(next_pop, axis=0)

    total_time = time.perf_counter() - train_start
    print(
        f"\nDone in {format_duration(total_time)} | "
        f"Best Obj: {best_objective:.1f} | "
        f"Score: {best_stats[0]:.0f} | Atk: {best_stats[1]:.1f} | Lines: {best_stats[2]:.1f}"
    )

    with open("bot_weights.json", "w") as f:
        json.dump(
            {
                "weights": best_weights.tolist(),
                "best_objective": best_objective,
                "avg_score": best_stats[0],
                "avg_attack": best_stats[1],
                "avg_lines": best_stats[2],
                "total_train_seconds": total_time,
            },
            f,
            indent=2,
        )

    print("Saved best weights to bot_weights.json")
    return best_weights


if __name__ == "__main__":
    train_genetic()