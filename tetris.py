from collections import deque
from enum import IntEnum
import random
import threading
import time
import numpy as np


class Piece(IntEnum):
    O = 0
    I = 1
    S = 2
    Z = 3
    L = 4
    J = 5
    T = 6


SHAPES = {
    Piece.O: [
        [(0, 0), (1, 0), (0, 1), (1, 1)],
        [(0, 0), (1, 0), (0, 1), (1, 1)],
        [(0, 0), (1, 0), (0, 1), (1, 1)],
        [(0, 0), (1, 0), (0, 1), (1, 1)],
    ],
    Piece.I: [
        [(0, 1), (1, 1), (2, 1), (3, 1)],
        [(2, 0), (2, 1), (2, 2), (2, 3)],
        [(0, 2), (1, 2), (2, 2), (3, 2)],
        [(1, 0), (1, 1), (1, 2), (1, 3)],
    ],
    Piece.S: [
        [(1, 0), (2, 0), (0, 1), (1, 1)],
        [(1, 0), (1, 1), (2, 1), (2, 2)],
        [(1, 1), (2, 1), (0, 2), (1, 2)],
        [(0, 0), (0, 1), (1, 1), (1, 2)],
    ],
    Piece.Z: [
        [(0, 0), (1, 0), (1, 1), (2, 1)],
        [(2, 0), (1, 1), (2, 1), (1, 2)],
        [(0, 1), (1, 1), (1, 2), (2, 2)],
        [(1, 0), (0, 1), (1, 1), (0, 2)],
    ],
    Piece.L: [
        [(2, 0), (0, 1), (1, 1), (2, 1)],
        [(1, 0), (1, 1), (1, 2), (2, 2)],
        [(0, 1), (1, 1), (2, 1), (0, 2)],
        [(0, 0), (1, 0), (1, 1), (1, 2)],
    ],
    Piece.J: [
        [(0, 0), (0, 1), (1, 1), (2, 1)],
        [(1, 0), (2, 0), (1, 1), (1, 2)],
        [(0, 1), (1, 1), (2, 1), (2, 2)],
        [(1, 0), (1, 1), (0, 2), (1, 2)],
    ],
    Piece.T: [
        [(1, 0), (0, 1), (1, 1), (2, 1)],
        [(1, 0), (1, 1), (2, 1), (1, 2)],
        [(0, 1), (1, 1), (2, 1), (1, 2)],
        [(1, 0), (0, 1), (1, 1), (1, 2)],
    ],
}

SRS_JLSTZ_KICKS = {
    (0, 1): [(0, 0), (-1, 0), (-1, -1), (0, 2), (-1, 2)],
    (1, 2): [(0, 0), (1, 0), (1, 1), (0, -2), (1, -2)],
    (2, 3): [(0, 0), (1, 0), (1, -1), (0, 2), (1, 2)],
    (3, 0): [(0, 0), (-1, 0), (-1, 1), (0, -2), (-1, -2)],
    (0, 3): [(0, 0), (1, 0), (1, -1), (0, 2), (1, 2)],
    (3, 2): [(0, 0), (-1, 0), (-1, 1), (0, -2), (-1, -2)],
    (2, 1): [(0, 0), (-1, 0), (-1, -1), (0, 2), (-1, 2)],
    (1, 0): [(0, 0), (1, 0), (1, 1), (0, -2), (1, -2)],
}

I_KICKS = [(0, 0), (-1, 0), (1, 0), (-2, 0), (2, 0), (0, -1), (0, 1)]
LINE_CLEAR_POINTS = [0, 40, 100, 300, 1200]
ATTACK_TABLE = {
    (1, False): 0,  # Single
    (2, False): 1,  # Double
    (3, False): 2,  # Triple
    (4, False): 4,  # Tetris
    (1, True): 2,   # T-Spin Single
    (2, True): 4,   # T-Spin Double
    (3, True): 6,   # T-Spin Triple
}


def compute_attack(lines_cleared, is_t_spin=False, is_perfect_clear=False):
    if lines_cleared <= 0:
        return 0
    if is_perfect_clear:
        return 10
    if is_t_spin:
        return ATTACK_TABLE.get((lines_cleared, True), lines_cleared * 2)
    return ATTACK_TABLE.get((lines_cleared, False), max(0, lines_cleared - 1))


def make_shared_bag_provider(seed=None):
    rng = random.Random(seed)
    lock = threading.Lock()
    history = []

    def _ensure_history(target_len):
        while len(history) < target_len:
            bag1, bag2 = list(Piece), list(Piece)
            rng.shuffle(bag1)
            rng.shuffle(bag2)
            history.extend(bag1)
            history.extend(bag2)

    def create_player_provider():
        cursor = 0

        def next_bag():
            nonlocal cursor
            with lock:
                _ensure_history(cursor + 14)
                chunk = history[cursor : cursor + 14]
                cursor += 14
                return chunk

        return next_bag

    return create_player_provider


class Tetris:
    Pieces = Piece 

    def __init__(
        self,
        height=20,
        width=10,
        gravity_speed=15,
        lock_delay=30,
        max_lock_resets=15,
        garbage_delay_ticks=30,
        tick_hz=60,
        buffer_size=8,
        on_lines_cleared=None,
        bag_provider=None,
    ):
        self.height = height
        self.width = width
        self.gravity_speed = gravity_speed
        self.lock_delay = lock_delay
        self.max_lock_resets = max_lock_resets
        self.garbage_delay_ticks = garbage_delay_ticks
        self.tick_hz = tick_hz
        self.action_buffer = deque(maxlen=buffer_size)
        self.on_lines_cleared = on_lines_cleared
        self.bag_provider = bag_provider

        self._lock = threading.RLock()
        self._running = False
        self._clock_thread = None
        self.queue = deque()
        self.reset()

    def _draw_bag_chunk(self):
        if self.bag_provider is not None:
            return list(self.bag_provider())
        bag1, bag2 = list(Piece), list(Piece)
        random.shuffle(bag1)
        random.shuffle(bag2)
        return bag1 + bag2

    def _default_pivot(self, piece):
        x_offset = 1 if piece == Piece.O else 2
        y_pos = -1 if piece == Piece.I else 0
        return {"x": self.width // 2 - x_offset, "y": y_pos}

    def _activate_piece(self, piece, *, reset_hold=False):
        self.current_piece = Piece(piece)
        self.current_rotation = 0
        self.fall_counter = 0
        self.lock_timer = 0
        self.lock_resets = 0
        self.last_was_rotation = False
        if reset_hold:
            self.can_hold = True
        self.current_pivot = self._default_pivot(self.current_piece)
        if self._check_collision(self.current_pivot, self.current_rotation):
            self.gameover = True

    def reset(self):
        with self._lock:
            self.board = np.zeros((self.width, self.height), dtype=bool)
            self.cleared_lines = 0
            self.garbage_received = 0
            self.pending_garbage = 0
            self._garbage_age = 0
            self.last_was_rotation = False
            self.last_move_label = ""
            self.score = 0
            self.gameover = False
            self.fall_counter = 0
            self.lock_timer = 0
            self.lock_resets = 0
            self.tick_count = 0
            self.held_piece = None
            self.can_hold = True
            self.action_buffer.clear()

            self.queue = deque(self._draw_bag_chunk())
            self._spawn_next_piece()
            return self.get_state_properties(self.board)

    def push_action(self, action):
        with self._lock:
            if isinstance(action, (list, tuple)):
                self.action_buffer.extend(action)
            elif action is not None:
                self.action_buffer.append(action)

    def clear_buffer(self):
        with self._lock:
            self.action_buffer.clear()

    def start_clock(self, tick_hz=None):
        if tick_hz is not None:
            self.tick_hz = tick_hz
        if self._running:
            return
        self._running = True
        self._clock_thread = threading.Thread(target=self._clock_loop, daemon=True)
        self._clock_thread.start()

    def stop_clock(self):
        self._running = False
        if self._clock_thread is not None:
            self._clock_thread.join(timeout=1.0)
            self._clock_thread = None

    def _clock_loop(self):
        interval = 1.0 / self.tick_hz if self.tick_hz else 0.0
        next_tick = time.perf_counter()
        while self._running:
            self.tick()
            if interval > 0:
                next_tick += interval
                sleep_time = next_tick - time.perf_counter()
                if sleep_time > 0:
                    time.sleep(sleep_time)
                else:
                    next_tick = time.perf_counter()

    def tick(self):
        with self._lock:
            action = self.action_buffer.popleft() if self.action_buffer else None
            return self._step_unlocked(action)

    def step(self, action=None):
        with self._lock:
            if action is None and self.action_buffer:
                action = self.action_buffer.popleft()
            return self._step_unlocked(action)

    def _step_unlocked(self, action=None):
        if self.gameover:
            return self.get_state_properties(self.board), 0.0, True

        self.tick_count += 1
        if self.pending_garbage > 0:
            self._garbage_age += 1

        lines = 0
        locked = False

        match action:
            case 0:
                self.move(-1)
            case 1:
                self.move(1)
            case 2:
                self.rotate(1)
            case 3:
                self.rotate(-1)
            case 4:
                lines, locked = self.drop()
                self.fall_counter = 0
            case 5:
                lines, locked = self.hard_drop()
            case 6:
                self.hold()

        if action != 5 and not self.gameover and not locked:
            if self._is_grounded():
                self.lock_timer += 1
                if self.lock_timer >= self.lock_delay:
                    lines += self._lock_piece()
                    locked = True
            else:
                self.fall_counter += 1
                if self.fall_counter >= self.gravity_speed:
                    self.fall_counter = 0
                    dropped_lines, step_locked = self.drop()
                    lines += dropped_lines
                    locked = step_locked

        if (
            locked
            and not self.gameover
            and lines == 0
            and self.pending_garbage > 0
            and self._garbage_age >= self.garbage_delay_ticks
        ):
            to_apply = self.pending_garbage
            self.pending_garbage = 0
            self._garbage_age = 0
            self._apply_garbage_unlocked(to_apply)

        reward = 1.0 + (lines ** 2) * self.width - (5.0 if self.gameover else 0.0)
        return self.get_state_properties(self.board), reward, self.gameover

    def queue_garbage(self, lines):
        if lines <= 0:
            return
        with self._lock:
            if not self.gameover:
                self.pending_garbage += int(lines)

    def cancel_or_send_garbage(self, attack_lines, opponent=None):
        if attack_lines <= 0:
            return 0
        with self._lock:
            attack = int(attack_lines)
            canceled = min(attack, self.pending_garbage)
            self.pending_garbage -= canceled
            if self.pending_garbage == 0:
                self._garbage_age = 0
            leftover = attack - canceled

        if leftover > 0 and opponent is not None:
            opponent.queue_garbage(leftover)
        return leftover

    def add_garbage(self, lines, hole_x=None):
        if lines <= 0:
            return
        with self._lock:
            self._apply_garbage_unlocked(lines, hole_x=hole_x)

    def _apply_garbage_unlocked(self, lines, hole_x=None):
        if self.gameover or lines <= 0:
            return

        n = min(int(lines), self.height)
        if np.any(self.board[:, :n]):
            self.gameover = True
            return

        new_board = np.zeros((self.width, self.height), dtype=bool)
        if n < self.height:
            new_board[:, : self.height - n] = self.board[:, n:]

        for row_offset in range(n):
            y = self.height - 1 - row_offset
            hole = random.randrange(self.width) if hole_x is None else (hole_x % self.width)
            new_board[:, y] = True
            new_board[hole, y] = False

        self.board = new_board
        self.garbage_received += n

        if self._check_collision(self.current_pivot, self.current_rotation):
            nudge_up = {"x": self.current_pivot["x"], "y": self.current_pivot["y"] - n}
            if not self._check_collision(nudge_up, self.current_rotation):
                self.current_pivot = nudge_up
            else:
                self.gameover = True

    def _is_t_spin(self):
        if self.current_piece != Piece.T or not self.last_was_rotation:
            return False

        cx = self.current_pivot["x"] + 1
        cy = self.current_pivot["y"] + 1
        corners = [
            (cx - 1, cy - 1),
            (cx + 1, cy - 1),
            (cx - 1, cy + 1),
            (cx + 1, cy + 1),
        ]
        occupied = sum(
            1
            for x, y in corners
            if x < 0 or x >= self.width or y < 0 or y >= self.height or self.board[x, y]
        )
        return occupied >= 3

    def _spawn_next_piece(self):
        piece = self.queue.popleft()
        if len(self.queue) <= 7:
            self.queue.extend(self._draw_bag_chunk())
        self.next_pieces = list(self.queue)[:5]
        self._activate_piece(piece, reset_hold=True)

    def _is_grounded(self):
        below = {"x": self.current_pivot["x"], "y": self.current_pivot["y"] + 1}
        return self._check_collision(below, self.current_rotation)

    def _on_manipulation(self, was_rotation=False):
        self.last_was_rotation = was_rotation
        if not self._is_grounded():
            self.lock_timer = 0
            self.lock_resets = 0
        elif self.lock_resets < self.max_lock_resets:
            self.lock_timer = 0
            self.lock_resets += 1

    def _get_piece_coords(self, pivot=None, rotation=None):
        pivot = self.current_pivot if pivot is None else pivot
        rotation = self.current_rotation if rotation is None else rotation
        return [(pivot["x"] + dx, pivot["y"] + dy) for dx, dy in SHAPES[self.current_piece][rotation]]

    def _check_collision(self, pivot, rotation):
        for x, y in self._get_piece_coords(pivot, rotation):
            if x < 0 or x >= self.width or y < 0 or y >= self.height or self.board[x, y]:
                return True
        return False

    def move(self, dx):
        if self.gameover:
            return False
        new_pivot = {"x": self.current_pivot["x"] + dx, "y": self.current_pivot["y"]}
        if not self._check_collision(new_pivot, self.current_rotation):
            self.current_pivot = new_pivot
            self._on_manipulation(was_rotation=False)
            return True
        return False

    def rotate(self, direction=1):
        if self.gameover:
            return False
        if self.current_piece == Piece.O:
            self._on_manipulation(was_rotation=True)
            return True

        old_rot = self.current_rotation
        new_rot = (old_rot + direction) % 4
        kicks = I_KICKS if self.current_piece == Piece.I else SRS_JLSTZ_KICKS.get((old_rot, new_rot), [(0, 0)])

        for kx, ky in kicks:
            candidate = {"x": self.current_pivot["x"] + kx, "y": self.current_pivot["y"] + ky}
            if not self._check_collision(candidate, new_rot):
                self.current_pivot = candidate
                self.current_rotation = new_rot
                self._on_manipulation(was_rotation=True)
                return True
        return False

    def drop(self):
        if self.gameover:
            return 0, False

        new_pivot = {"x": self.current_pivot["x"], "y": self.current_pivot["y"] + 1}
        if not self._check_collision(new_pivot, self.current_rotation):
            self.current_pivot = new_pivot
            self.last_was_rotation = False
            self.lock_timer = 0
            return 0, False

        if self.lock_timer >= self.lock_delay:
            return self._lock_piece(), True
        return 0, False

    def hard_drop(self):
        if self.gameover:
            return 0, False

        x = self.current_pivot["x"]
        y = self.current_pivot["y"]
        moved = False
        while not self._check_collision({"x": x, "y": y + 1}, self.current_rotation):
            y += 1
            moved = True

        self.current_pivot = {"x": x, "y": y}
        if moved:
            self.last_was_rotation = False
        return self._lock_piece(), True

    def hold(self):
        if self.gameover or not self.can_hold:
            return False

        self.can_hold = False
        if self.held_piece is None:
            self.held_piece = self.current_piece
            self._spawn_next_piece()
            self.can_hold = False
        else:
            incoming = self.held_piece
            self.held_piece = self.current_piece
            self._activate_piece(incoming, reset_hold=False)
        return True

    def _lock_piece(self):
        t_spin = self._is_t_spin()
        for x, y in self._get_piece_coords():
            self.board[x, y] = True

        lines = self._clear_lines()
        perfect_clear = lines > 0 and bool(np.all(~self.board))

        self.cleared_lines += lines
        self.score += LINE_CLEAR_POINTS[lines]

        if lines > 0:
            self.last_move_label = self._format_clear_label(lines, t_spin, perfect_clear)
            if self.on_lines_cleared is not None:
                self.on_lines_cleared(lines, t_spin, perfect_clear)

        self._spawn_next_piece()
        return lines

    @staticmethod
    def _format_clear_label(lines, t_spin, perfect_clear):
        if perfect_clear:
            return f"PERFECT CLEAR ({lines})"
        if t_spin:
            return {1: "T-SPIN SINGLE", 2: "T-SPIN DOUBLE", 3: "T-SPIN TRIPLE"}.get(
                lines, f"T-SPIN ({lines})"
            )
        return {1: "SINGLE", 2: "DOUBLE", 3: "TRIPLE", 4: "TETRIS"}.get(
            lines, f"{lines} LINES"
        )

    def _clear_lines(self):
        full_rows = [y for y in range(self.height) if np.all(self.board[:, y])]
        if not full_rows:
            return 0

        remaining_rows = [y for y in range(self.height) if y not in full_rows]
        new_board = np.zeros((self.width, self.height), dtype=bool)
        new_board[:, len(full_rows) :] = self.board[:, remaining_rows]
        self.board = new_board
        return len(full_rows)

    def get_snapshot(self):
        with self._lock:
            return {
                "board": self.board.copy(),
                "active_coords": [] if self.gameover else self._get_piece_coords(),
                "current_piece": self.current_piece,
                "held_piece": self.held_piece,
                "can_hold": self.can_hold,
                "next_pieces": list(self.next_pieces),
                "score": self.score,
                "cleared_lines": self.cleared_lines,
                "garbage_received": self.garbage_received,
                "pending_garbage": self.pending_garbage,
                "last_move_label": self.last_move_label,
                "gameover": self.gameover,
                "tick_count": self.tick_count,
            }

    def get_state_properties(self, board=None):
        board = self.board if board is None else board

        has_block = np.any(board, axis=1)
        first_filled_y = np.argmax(board, axis=1)

        heights = np.where(has_block, self.height - first_filled_y, 0)
        aggregate_height = int(np.sum(heights))
        bumpiness = int(np.sum(np.abs(np.diff(heights))))

        y_indices = np.arange(self.height)[None, :]
        below_top = y_indices > first_filled_y[:, None]
        holes = int(np.sum(np.where(has_block[:, None] & below_top & (~board), 1, 0)))

        return np.array(
            [self.cleared_lines, holes, bumpiness, aggregate_height], dtype=np.float32
        )