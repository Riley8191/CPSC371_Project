import json
import pygame
from tetris import Tetris, make_shared_bag_provider
from train_bot_state import choose_best_placement

with open("bot_weights.json") as f:
    BOT_WEIGHTS = json.load(f)["weights"]

def step_bot_towards_target(bot_game: Tetris, weights, target_cache: dict):
    snap = bot_game.get_snapshot()
    if snap["gameover"]:
        return

    piece_sig = (snap["tick_count"] == 0, snap["current_piece"], snap["cleared_lines"], len(snap["next_pieces"]))
    if target_cache.get("last_piece") != snap["current_piece"] or target_cache.get("target") is None:
        target_cache["target"] = choose_best_placement(bot_game, weights)
        target_cache["last_piece"] = snap["current_piece"]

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