import json
import os
import numpy as np
import pygame
from tetris import SHAPES, Tetris, compute_attack, make_shared_bag_provider
from train_bot_state import choose_best_placement

BG_COLOR = (18, 20, 28)
PANEL_COLOR = (28, 32, 44)
GRID_COLOR = (40, 45, 60)
LOCKED_COLOR = (135, 145, 170)
GARBAGE_QUEUE_COLOR = (240, 85, 85)
DIVIDER_COLOR = (75, 85, 110)
TEXT_COLOR = (235, 240, 250)
MUTED_COLOR = (120, 128, 150)
WIN_COLOR = (90, 235, 130)
LOSE_COLOR = (255, 90, 90)
CALLOUT_COLOR = (255, 205, 80)

PIECE_COLORS = [
    (255, 255, 0),    # O
    (0, 255, 255),    # I
    (0, 255, 0),      # S
    (255, 0, 0),      # Z
    (255, 165, 0),    # L
    (0, 0, 255),      # J
    (148, 0, 211),    # T
]

DEFAULT_WEIGHTS = np.array([2.0, 0.5, -1.2, -0.25, -0.45, 0.3], dtype=np.float32)
BOT_FRAME_INTERVAL = 3
BOT_1_RANK = 0
BOT_2_RANK = 1


def load_bot_pair(weights_path="bot_weights.json", pool_path="pvp_bot_pool.json"):
    bot1_name, bot1_w = "BOT 1", DEFAULT_WEIGHTS.copy()
    bot2_name, bot2_w = "BOT 2", DEFAULT_WEIGHTS.copy()

    if os.path.exists(weights_path):
        with open(weights_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if "weights" in data:
            bot1_w = np.asarray(data["weights"], dtype=np.float32)
            bot2_w = bot1_w.copy()
            src = data.get("source") or "champion"
            bot1_name = f"BOT 1 ({src})"
            bot2_name = f"BOT 2 ({src})"

    if os.path.exists(pool_path):
        with open(pool_path, "r", encoding="utf-8") as f:
            pool = json.load(f)
        if isinstance(pool, list) and len(pool) >= 2:
            bot1_name = pool[BOT_1_RANK].get("name", "BOT 1")
            bot1_w = np.asarray(pool[0]["weights"], dtype=np.float32)
            bot2_name = pool[BOT_2_RANK].get("name", "BOT 2")
            bot2_w = np.asarray(pool[1]["weights"], dtype=np.float32)
        elif isinstance(pool, list) and len(pool) == 1:
            bot1_name = pool[0].get("name", "BOT 1")
            bot1_w = np.asarray(pool[0]["weights"], dtype=np.float32)
            bot2_name = f"{bot1_name} (mirror)"
            bot2_w = bot1_w.copy()

    return (bot1_name, bot1_w), (bot2_name, bot2_w)


def step_bot_towards_target(bot_game: Tetris, weights, target_cache: dict):
    snap = bot_game.get_snapshot()
    if snap["gameover"]:
        return

    piece_sig = (
        snap["tick_count"] == 0,
        snap["current_piece"],
        snap["cleared_lines"],
        len(snap["next_pieces"]),
    )
    if target_cache.get("last_piece") != snap["current_piece"] or target_cache.get("target") is None:
        target_cache["target"] = choose_best_placement(bot_game, weights)
        target_cache["last_piece"] = snap["current_piece"]
        target_cache["last_sig"] = piece_sig

    target = target_cache["target"]
    if target is None:
        bot_game.push_action(5)
        target_cache["target"] = None
        return

    target_rot, target_x = target
    if bot_game.current_rotation != target_rot:
        bot_game.push_action(2)
    elif bot_game.current_pivot["x"] < target_x:
        bot_game.push_action(1)
    elif bot_game.current_pivot["x"] > target_x:
        bot_game.push_action(0)
    else:
        bot_game.push_action(5)
        target_cache["target"] = None


def draw_mini_piece(surface, piece_id, origin_x, origin_y, cell_size, color):
    if piece_id is None:
        return
    for dx, dy in SHAPES[piece_id][0]:
        rect = pygame.Rect(
            origin_x + dx * cell_size,
            origin_y + dy * cell_size,
            cell_size,
            cell_size,
        )
        pygame.draw.rect(surface, color, rect)
        pygame.draw.rect(surface, PANEL_COLOR, rect, 1)


def draw_player_board(
    surface,
    snap,
    player_label,
    is_winner,
    origin_x,
    board_w,
    board_h,
    sidebar_w,
    block_size,
    font,
    small_font,
):
    board = snap["board"]

    for x in range(board.shape[0] + 1):
        px = origin_x + x * block_size
        pygame.draw.line(surface, GRID_COLOR, (px, 0), (px, board_h))
    for y in range(board.shape[1] + 1):
        py = y * block_size
        pygame.draw.line(surface, GRID_COLOR, (origin_x, py), (origin_x + board_w, py))

    for x in range(board.shape[0]):
        for y in range(board.shape[1]):
            if board[x, y]:
                rect = pygame.Rect(
                    origin_x + x * block_size,
                    y * block_size,
                    block_size,
                    block_size,
                )
                pygame.draw.rect(surface, LOCKED_COLOR, rect)
                pygame.draw.rect(surface, BG_COLOR, rect, 1)

    if not snap["gameover"]:
        active_color = PIECE_COLORS[snap["current_piece"]]
        for x, y in snap["active_coords"]:
            if 0 <= x < board.shape[0] and 0 <= y < board.shape[1]:
                rect = pygame.Rect(
                    origin_x + x * block_size,
                    y * block_size,
                    block_size,
                    block_size,
                )
                pygame.draw.rect(surface, active_color, rect)
                pygame.draw.rect(surface, BG_COLOR, rect, 1)

    sb_x = origin_x + board_w
    pygame.draw.rect(surface, PANEL_COLOR, (sb_x, 0, sidebar_w, board_h))
    pad_x = sb_x + 14

    surface.blit(
        font.render(player_label, True, WIN_COLOR if is_winner else TEXT_COLOR),
        (pad_x, 10),
    )
    surface.blit(small_font.render(f"Score: {snap['score']}", True, TEXT_COLOR), (pad_x, 35))
    surface.blit(small_font.render(f"Lines: {snap['cleared_lines']}", True, TEXT_COLOR), (pad_x, 54))

    pending_color = GARBAGE_QUEUE_COLOR if snap["pending_garbage"] > 0 else MUTED_COLOR
    surface.blit(
        small_font.render(f"Queued: {snap['pending_garbage']}", True, pending_color),
        (pad_x, 73),
    )

    bar_w = 8
    bar_x = sb_x + sidebar_w - bar_w - 6
    bar_h = min(snap["pending_garbage"], board.shape[1]) * block_size
    if bar_h > 0:
        pygame.draw.rect(surface, GARBAGE_QUEUE_COLOR, (bar_x, board_h - bar_h, bar_w, bar_h))

    surface.blit(small_font.render("HOLD", True, MUTED_COLOR), (pad_x, 98))
    hold_box = pygame.Rect(pad_x, 116, 100, 50)
    pygame.draw.rect(surface, BG_COLOR, hold_box)
    pygame.draw.rect(surface, GRID_COLOR, hold_box, 1)

    held_id = snap["held_piece"]
    if held_id is not None:
        raw_color = PIECE_COLORS[held_id]
        hold_color = raw_color if snap["can_hold"] else tuple(c // 3 for c in raw_color)
        draw_mini_piece(surface, held_id, pad_x + 12, 124, 11, hold_color)

    surface.blit(small_font.render("NEXT", True, MUTED_COLOR), (pad_x, 174))
    for idx, piece_id in enumerate(snap["next_pieces"][:5]):
        draw_mini_piece(surface, piece_id, pad_x + 12, 194 + idx * 42, 10, PIECE_COLORS[piece_id])

    if snap["last_move_label"]:
        surface.blit(
            small_font.render(snap["last_move_label"], True, CALLOUT_COLOR),
            (pad_x, board_h - 24),
        )

    if snap["gameover"] or is_winner:
        overlay = pygame.Surface((board_w, board_h), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 165))
        surface.blit(overlay, (origin_x, 0))

        msg = "WINNER!" if is_winner and not snap["gameover"] else "KO"
        color = WIN_COLOR if is_winner and not snap["gameover"] else LOSE_COLOR
        label = font.render(msg, True, color)
        rect = label.get_rect(center=(origin_x + board_w // 2, board_h // 2))
        surface.blit(label, rect)


def main():
    pygame.init()

    (bot1_name, bot1_w), (bot2_name, bot2_w) = load_bot_pair()
    cache_1 = {"last_piece": None, "target": None}
    cache_2 = {"last_piece": None, "target": None}

    players = {}

    def make_clear_callback(attacker_key, defender_key):
        def on_clear(lines, t_spin, perfect_clear):
            attack = compute_attack(lines, is_t_spin=t_spin, is_perfect_clear=perfect_clear)
            attacker = players.get(attacker_key)
            defender = players.get(defender_key)
            if attacker is not None and defender is not None and attack > 0:
                attacker.cancel_or_send_garbage(attack, opponent=defender)

        return on_clear

    def build_match():
        bag_provider = make_shared_bag_provider()
        players["p1"] = Tetris(
            height=20,
            width=10,
            gravity_speed=30,
            lock_delay=30,
            garbage_delay_ticks=30,
            tick_hz=60,
            on_lines_cleared=make_clear_callback("p1", "p2"),
            bag_provider=bag_provider(),
        )
        players["p2"] = Tetris(
            height=20,
            width=10,
            gravity_speed=30,
            lock_delay=30,
            garbage_delay_ticks=30,
            tick_hz=60,
            on_lines_cleared=make_clear_callback("p2", "p1"),
            bag_provider=bag_provider(),
        )
        cache_1.clear()
        cache_2.clear()
        players["p1"].start_clock()
        players["p2"].start_clock()
        return players["p1"], players["p2"]

    p1, p2 = build_match()

    block_size = 28
    board_px_w = p1.width * block_size
    board_px_h = p1.height * block_size
    sidebar_px_w = 165
    pane_w = board_px_w + sidebar_px_w
    divider_w = 6
    banner_h = 34

    total_w = pane_w * 2 + divider_w
    total_h = board_px_h + banner_h
    screen = pygame.display.set_mode((total_w, total_h))
    pygame.display.set_caption("1v1 Tetris (Bot vs Bot)")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("arial", 20, bold=True)
    small_font = pygame.font.SysFont("arial", 15)
    board_surface = pygame.Surface((total_w, board_px_h))

    frame_idx = 0
    running = True
    try:
        while running:
            frame_idx += 1

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_r:
                        s1 = p1.get_snapshot()
                        s2 = p2.get_snapshot()
                        if s1["gameover"] or s2["gameover"]:
                            p1.stop_clock()
                            p2.stop_clock()
                            p1, p2 = build_match()

            if frame_idx % BOT_FRAME_INTERVAL == 0:
                step_bot_towards_target(p1, bot1_w, cache_1)
                step_bot_towards_target(p2, bot2_w, cache_2)

            s1 = p1.get_snapshot()
            s2 = p2.get_snapshot()

            p1_won = s2["gameover"] and not s1["gameover"]
            p2_won = s1["gameover"] and not s2["gameover"]

            screen.fill(BG_COLOR)
            pygame.draw.rect(screen, PANEL_COLOR, (0, 0, total_w, banner_h))

            if s1["gameover"] or s2["gameover"]:
                if p1_won:
                    status_text, status_color = f"{bot1_name} WINS! Press R for rematch", WIN_COLOR
                elif p2_won:
                    status_text, status_color = f"{bot2_name} WINS! Press R for rematch", WIN_COLOR
                else:
                    status_text, status_color = "DRAW! Press R for rematch", TEXT_COLOR
            else:
                status_text = f"Bot vs Bot: {bot1_name} vs {bot2_name}   |   R: Rematch (after KO)"
                status_color = MUTED_COLOR

            screen.blit(small_font.render(status_text, True, status_color), (14, 8))

            board_surface.fill(BG_COLOR)
            draw_player_board(
                board_surface,
                s1,
                bot1_name,
                p1_won,
                0,
                board_px_w,
                board_px_h,
                sidebar_px_w,
                block_size,
                font,
                small_font,
            )

            div_x = pane_w
            pygame.draw.rect(board_surface, DIVIDER_COLOR, (div_x, 0, divider_w, board_px_h))

            draw_player_board(
                board_surface,
                s2,
                bot2_name,
                p2_won,
                div_x + divider_w,
                board_px_w,
                board_px_h,
                sidebar_px_w,
                block_size,
                font,
                small_font,
            )

            screen.blit(board_surface, (0, banner_h))
            pygame.display.flip()
            clock.tick(60)
    finally:
        p1.stop_clock()
        p2.stop_clock()
        pygame.quit()


if __name__ == "__main__":
    main()