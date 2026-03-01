from __future__ import annotations
from typing import List
import numpy as np
import math


class Agent:
    def __init__(self, seed: int | None = None):
        self.rng = np.random.default_rng(seed)
        self.max_depth = 2 #chatgpt me diria que podria incrementar esto, pero me da miedo que se vuelva muy lento y no pase el limite pipipipi

        self.weights = np.array([
            [65536, 32768, 16384, 8192],
            [512, 1024, 2048, 4096],
            [256, 128, 64, 32],
            [2, 4, 8, 16]
        ], dtype=np.float64)

    def act(self, board: np.ndarray, legal_actions: List[str]) -> str:
        if not legal_actions:
            return "up"

        best_score = -float("inf")
        best_action = legal_actions[0]

        for action in legal_actions:
            new_board, moved, _ = self.simulate_move(board, action)
            if not moved:
                continue

            score = self.expectimax(new_board, self.max_depth, False)

            if score > best_score:
                best_score = score
                best_action = action

        return best_action

    def expectimax(self, board, depth, is_player):
        if depth == 0:
            return self.evaluate(board)

        if is_player:
            best = -float("inf")
            for action in ["up", "down", "left", "right"]:
                new_board, moved, _ = self.simulate_move(board, action)
                if not moved:
                    continue
                best = max(best, self.expectimax(new_board, depth - 1, False))
            return best

        else:
            empty = list(zip(*np.where(board == 0)))
            if not empty:
                return self.evaluate(board)

            total = 0.0
            for r, c in empty:
                for value, prob in [(2, 0.9), (4, 0.1)]:
                    new_board = board.copy()
                    new_board[r, c] = value
                    total += prob * self.expectimax(new_board, depth - 1, True)

            return total / len(empty)

    def evaluate(self, board):
        board = board.astype(np.float64)

        empty_cells = np.sum(board == 0)

        weighted = np.sum(board * self.weights)

        smoothness = 0
        for r in range(4):
            for c in range(4):
                if board[r, c] != 0:
                    v = math.log2(board[r, c])
                    for dr, dc in [(0, 1), (1, 0)]:
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < 4 and 0 <= nc < 4 and board[nr, nc] != 0:
                            smoothness -= abs(v - math.log2(board[nr, nc]))

        return (
            weighted
            + empty_cells * 10000
            + smoothness * 10
        )

    def simulate_move(self, board, action):
        board = board.copy()
        reward_total = 0
        moved_any = False

        if action in ("left", "right"):
            for i in range(4):
                row = board[i, :]
                if action == "right":
                    row = row[::-1]
                new_row, moved, reward = self.merge_line(row)
                if action == "right":
                    new_row = new_row[::-1]
                if moved:
                    moved_any = True
                reward_total += reward
                board[i, :] = new_row
        else:
            for j in range(4):
                col = board[:, j]
                if action == "down":
                    col = col[::-1]
                new_col, moved, reward = self.merge_line(col)
                if action == "down":
                    new_col = new_col[::-1]
                if moved:
                    moved_any = True
                reward_total += reward
                board[:, j] = new_col

        return board, moved_any, reward_total

    def merge_line(self, line):
        original = line.copy()
        nonzero = original[original != 0].tolist()
        merged = []
        reward = 0

        i = 0
        while i < len(nonzero):
            if i + 1 < len(nonzero) and nonzero[i] == nonzero[i + 1]:
                v = nonzero[i] * 2
                merged.append(v)
                reward += v
                i += 2
            else:
                merged.append(nonzero[i])
                i += 1

        new_line = np.zeros_like(original)
        new_line[: len(merged)] = merged

        moved = not np.array_equal(new_line, original)
        return new_line, moved, reward
