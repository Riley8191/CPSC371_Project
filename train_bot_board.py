import json
import time
import numpy as np
from tetris import Tetris


class BoardNet:
    def __init__(self, board_cells: int, hidden_dim: int = 32, rng: np.random.Generator = None):
        if rng is None:
            rng = np.random.default_rng()
        in_dim = board_cells + 1 
        scale1 = np.sqrt(2.0 / in_dim)
        scale2 = np.sqrt(1.0 / hidden_dim)

        self.w1 = rng.normal(0.0, scale1, size=(in_dim, hidden_dim)).astype(np.float32)
        self.b1 = np.zeros(hidden_dim, dtype=np.float32)
        self.w2 = rng.normal(0.0, scale2, size=(hidden_dim, 1)).astype(np.float32)
        self.b2 = np.zeros(1, dtype=np.float32)

    @property
    def param_count(self) -> int:
        return self.w1.size + self.b1.size + self.w2.size + self.b2.size

    def get_flat_params(self) -> np.ndarray:
        return np.concatenate([
            self.w1.ravel(),
            self.b1.ravel(),
            self.w2.ravel(),
            self.b2.ravel(),
        ])

    def set_flat_params(self, flat: np.ndarray, hidden_dim: int, board_cells: int):
        in_dim = board_cells + 1
        idx = 0

        n_w1 = in_dim * hidden_dim
        self.w1 = flat[idx : idx + n_w1].reshape(in_dim, hidden_dim).astype(np.float32)
        idx += n_w1

        n_b1 = hidden_dim
        self.b1 = flat[idx : idx + n_b1].reshape(hidden_dim).astype(np.float32)
        idx += n_b1

        n_w2 = hidden_dim
        self.w2 = flat[idx : idx + n_w2].reshape(hidden_dim, 1).astype(np.float32)
        idx += n_w2

        self.b2 = flat[idx:].reshape(1).astype(np.float32)

    def predict_batch(self, inputs: np.ndarray) -> np.ndarray:
        h = np.tanh(inputs @ self.w1 + self.b1)
        out = (h @ self.w2 + self.b2).squeeze(-1)
        return out


def simulate_board_placements(game: Tetris):
    placements = []
    piece_id = game.current_piece
    num_rotations = (
        1
        if piece_id == game.Pieces.O.value
        else (2 if piece_id in (game.Pieces.I.value, game.Pieces.S.value, game.Pieces.Z.value) else 4)
    )

    for rot in range(num_rotations):
        shape = game.SHAPES[piece_id][rot]
        min_dx = min(dx for dx, _ in shape)
        max_dx = max(dx for dx, _ in shape)

        for target_x in range(-min_dx, game.width - max_dx):
            pivot = {"x": target_x, "y": 0}
            if game._check_collision(pivot, rot):
                continue

            while not game._check_collision({"x": pivot["x"], "y": pivot["y"] + 1}, rot):
                pivot["y"] += 1

            sim_board = game.board.copy()
            for x, y in game._get_piece_coords(pivot, rot):
                sim_board[x, y] = True

            full_rows = [y for y in range(game.height) if np.all(sim_board[:, y])]
            lines = len(full_rows)
            if lines > 0:
                remaining = [y for y in range(game.height) if y not in full_rows]
                cleared = np.zeros_like(sim_board)
                cleared[:, lines:] = sim_board[:, remaining]
                sim_board = cleared

            board_vec = sim_board.astype(np.float32).ravel()
            feat = np.append(board_vec, np.float32(lines * 0.25))
            placements.append((rot, target_x, feat))

    return placements


def choose_best_placement_net(game: Tetris, net: BoardNet):
    placements = simulate_board_placements(game)
    if not placements:
        return None

    batch_inputs = np.stack([p[2] for p in placements], axis=0)
    scores = net.predict_batch(batch_inputs)
    best_idx = int(np.argmax(scores))
    rot, target_x, _ = placements[best_idx]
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


def evaluate_net(net: BoardNet, episodes=2, max_pieces=250):
    total_lines = 0
    total_pieces = 0

    for _ in range(episodes):
        game = Tetris(gravity_speed=1000, lock_delay=1000)
        pieces = 0
        while not game.gameover and pieces < max_pieces:
            move = choose_best_placement_net(game, net)
            if move is None:
                game.step(5)
            else:
                execute_placement(game, move[0], move[1])
            pieces += 1
        total_lines += game.cleared_lines
        total_pieces += pieces

    fitness = (total_lines / episodes) * 10.0 + (total_pieces / episodes) * 0.05
    return fitness, total_lines / episodes, total_pieces


def format_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.2f}s"
    mins = int(seconds // 60)
    rem = seconds % 60
    return f"{mins}m {rem:.1f}s"


def train_board_bot(
    generations=200,
    pop_size=24,
    hidden_dim=32,
    elite_frac=0.25,
    mutation_std=0.08,
    episodes_per_eval=2,
    max_pieces=250,
    seed=42,
):
    rng = np.random.default_rng(seed)
    probe = Tetris()
    board_cells = probe.width * probe.height
    template_net = BoardNet(board_cells=board_cells, hidden_dim=hidden_dim, rng=rng)
    param_dim = template_net.param_count

    print(f"Training full-board bot ({probe.width}x{probe.height} = {board_cells} cells + 1 line feature)")
    print(f"Network: {board_cells + 1} -> {hidden_dim} -> 1 ({param_dim:,} parameters) | Pop: {pop_size} | Gens: {generations}\n")

    population = rng.normal(0.0, 0.15, size=(pop_size, param_dim)).astype(np.float32)
    n_elite = max(2, int(pop_size * elite_frac))

    best_params = population[0].copy()
    best_fitness = -1e18
    best_avg_lines = 0.0

    train_start = time.perf_counter()
    gen_times = []

    for gen in range(1, generations + 1):
        gen_start = time.perf_counter()
        fitnesses = np.zeros(pop_size, dtype=np.float32)
        avg_lines_arr = np.zeros(pop_size, dtype=np.float32)
        gen_pieces = 0

        for i in range(pop_size):
            net = BoardNet(board_cells=board_cells, hidden_dim=hidden_dim)
            net.set_flat_params(population[i], hidden_dim=hidden_dim, board_cells=board_cells)
            fit, avg_l, pcs = evaluate_net(net, episodes=episodes_per_eval, max_pieces=max_pieces)
            fitnesses[i] = fit
            avg_lines_arr[i] = avg_l
            gen_pieces += pcs

        ranked = np.argsort(fitnesses)[::-1]
        population = population[ranked]
        fitnesses = fitnesses[ranked]
        avg_lines_arr = avg_lines_arr[ranked]

        if float(fitnesses[0]) > best_fitness:
            best_fitness = float(fitnesses[0])
            best_avg_lines = float(avg_lines_arr[0])
            best_params = population[0].copy()

        gen_elapsed = time.perf_counter() - gen_start
        gen_times.append(gen_elapsed)
        total_elapsed = time.perf_counter() - train_start
        avg_gen_time = float(np.mean(gen_times))
        eta = avg_gen_time * (generations - gen)
        sps = gen_pieces / max(gen_elapsed, 1e-6)

        print(
            f"Gen {gen:02d}/{generations:02d} | "
            f"Best Lines: {avg_lines_arr[0]:5.1f} | "
            f"Fit: {fitnesses[0]:6.2f} | "
            f"Gen Time: {gen_elapsed:5.2f}s | "
            f"Speed: {sps:6.0f} pcs/s | "
            f"Elapsed: {format_duration(total_elapsed)} | "
            f"ETA: {format_duration(eta)}"
        )

        elites = population[:n_elite]
        next_pop = [elites[0].copy()]
        while len(next_pop) < pop_size:
            p_a, p_b = elites[rng.choice(n_elite, size=2, replace=False)]
            mask = rng.random(param_dim) < 0.5
            child = np.where(mask, p_a, p_b) + rng.normal(0.0, mutation_std, size=param_dim).astype(np.float32)
            next_pop.append(child)
        population = np.stack(next_pop, axis=0)

    total_time = time.perf_counter() - train_start
    print(f"\nDone in {format_duration(total_time)} (avg {np.mean(gen_times):.2f}s/gen)")
    print(f"Best fitness: {best_fitness:.2f} | Best avg lines: {best_avg_lines:.1f}")

    save_data = {
        "board_cells": board_cells,
        "hidden_dim": hidden_dim,
        "best_fitness": best_fitness,
        "best_avg_lines": best_avg_lines,
        "total_train_seconds": total_time,
        "params": best_params.tolist(),
    }
    with open("board_bot_weights.json", "w") as f:
        json.dump(save_data, f)
    print("Saved trained weights to board_bot_weights.json")


if __name__ == "__main__":
    train_board_bot()