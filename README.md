# CPSC371_Project: Competitive 1v1 Tetris AI via Genetic Algorithms

A Python project for evolving, ranking, and visually testing competitive 1v1 player-versus-player (PvP) Tetris agents using genetic algorithms, vectorized board heuristics, and Elo round-robin evaluation.

## Repository Structure
* **`ProjectWriteUp.pdf`** — The paper for this project explaining the theory behind the implementation and analysis of the outcomes of this project.
* **`tetris.py`** — Core 1v1 Tetris simulation engine supporting guideline 7-bag piece generation (including shared bag providers for fair 1v1 matches), Super Rotation System (SRS) wall kicks (`JLSTZ` and `I` kick tables), hold mechanics, T-spin and Perfect Clear detection, attack computation, garbage queueing/delay ticks, and garbage cancellation.
* **`train_bot_state.py`** — Placement simulation, vectorized NumPy board feature extraction, and genetic algorithm training focused on solo board evaluation and attack-per-tick optimization.
* **`train_bot_pvp.py`** — Headless 1v1 PvP genetic trainer with diverse population initialization, tactical archetypes, mutation/random immigrants to avoid weight stagnation, and bot pool management.
* **`rank_bots.py`** — Pool consolidation, duplicate weight filtering, and round-robin Elo ranking (with support for parallel execution across worker processes and multi-game pairings with side swapping).
* **`play_tetris.py`** — Real-time Pygame interface for 1v1 Human-vs.-Bot play.
* **`bot_vs_bot.py`** — Real-time Pygame visualizer for watching 1v1 Bot-vs.-Bot matches.
* **`bot_weights.json`** — Saved heuristic weight vector and metadata for the active/champion bot.
* **`pvp_bot_pool.json`** — Consolidated pool of evolved bot candidates, weights, win/loss records, and Elo ratings.
* **`bot_runs/`** — Directory containing saved training run outputs and pool snapshots.

## Getting Started

### Prerequisites
Make sure you have Python 3 installed along with the required packages:

```bash
pip install numpy pygame
```

### Playing & Visualizing Matches
* **Human vs. Bot (Pygame):**
  ```bash
  python play_tetris.py
  ```
* **Bot vs. Bot (Pygame):**
  ```bash
  python bot_vs_bot.py
  ```

### Training & Ranking Bots
* **Train in 1v1 PvP:**
  ```bash
  python train_bot_pvp.py
  ```
* **Rank / Re-rank Bots in pvp_bot_pool.json via Elo:**
  ```bash
  python rank_bots.py
  ```
