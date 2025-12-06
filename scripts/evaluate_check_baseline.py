#!/usr/bin/env python3
"""Evaluate a simple baseline that always plays a checking move when available.

Strategy:
 - Reconstruct `chess.Board` from the encoded `X` (69 tokens) in the dataset.
 - For each legal move, test whether it gives check (push -> is_check()).
 - If any checking moves exist, pick the one with the smallest move id (deterministic).
 - Otherwise pick the legal move with the smallest move id.

Saves per-example JSON and prints summary accuracy.
"""

import json
import os
from typing import Any, Dict

import chess
import numpy as np
import random

from dataset import ChessTRMDataset
from encoder import MoveEncoder


def tokens_to_board(x_tokens: np.ndarray) -> chess.Board:
    """Reconstruct a chess.Board from the 69-token encoding used in the dataset.

    Format (see preprocessing/json_to_npz.py):
      - first 64 tokens: piece encoding per square (0 none, 1 pawn white, 2 knight white, ... +6 for black)
      - next 4 tokens: castling rights
      - last token: turn (21 white, 22 black)
    """
    b = chess.Board.empty()
    # first 64 tokens correspond to chess.SQUARES order
    for sq_idx, token in enumerate(x_tokens[:64]):
        t = int(token)
        if t == 0:
            continue
        # map token back to piece type and color
        # token mapping in json_to_npz.BoardEncoder.piece_token
        if t <= 6:
            color = chess.WHITE
            piece_type = {
                1: chess.PAWN,
                2: chess.KNIGHT,
                3: chess.BISHOP,
                4: chess.ROOK,
                5: chess.QUEEN,
                6: chess.KING,
            }[t]
        else:
            color = chess.BLACK
            tt = t - 6
            piece_type = {
                1: chess.PAWN,
                2: chess.KNIGHT,
                3: chess.BISHOP,
                4: chess.ROOK,
                5: chess.QUEEN,
                6: chess.KING,
            }[tt]
        piece = chess.Piece(piece_type, color)
        b.set_piece_at(sq_idx, piece)

    # castling rights tokens: indices 64..67
    # tokens are 13/14 for white kingside present/absent, etc.
    wk = x_tokens[64]
    wq = x_tokens[65]
    bk = x_tokens[66]
    bq = x_tokens[67]
    # reset castling rights then set according to tokens
    b.clear_stack()  # ensure move stack empty
    b.clear_board_flags = True
    b.clear_castling_rights = True
    # chess.Board tracks castling rights via castling_xxx attributes; easiest is to reconstruct from FEN parts
    # We'll construct FEN manually: piece placement + active color + castling string + enpassant '-' + '0 1'
    # piece placement from board above
    board_fen = b.board_fen()
    # castling string
    castling = ""
    if wk == 13:
        castling += "K"
    if wq == 15:
        castling += "Q"
    if bk == 17:
        castling += "k"
    if bq == 19:
        castling += "q"
    if castling == "":
        castling = "-"

    # turn token at index 68: 21 white, 22 black
    turn_token = int(x_tokens[68])
    turn = "w" if turn_token == 21 else "b"

    fen = f"{board_fen} {turn} {castling} - 0 1"
    return chess.Board(fen)


def evaluate(val_file: str, out_json: str = "check_baseline_results.json") -> None:
    val_ds = ChessTRMDataset(val_file)
    move_encoder = MoveEncoder()
    move_encoder.load("data/move_encoder.pkl")

    N = len(val_ds)
    results = []
    correct = 0
    had_check = 0

    for i in range(N):
        x, y = val_ds.X[i], int(val_ds.Y[i])
        pid = (
            val_ds.ids[i].decode("utf-8")
            if isinstance(val_ds.ids[i], (bytes, bytearray))
            else str(val_ds.ids[i])
        )
        board = tokens_to_board(x)

        legal_moves = list(board.legal_moves)
        # collect (move_token, move_id, is_check)
        move_candidates = []
        for m in legal_moves:
            tok = move_encoder.move_to_token(m)
            mid = move_encoder.token_to_id.get(tok)
            if mid is None:
                continue
            b2 = board.copy()
            b2.push(m)
            is_check = b2.is_check()
            moved_piece = board.piece_at(m.from_square)
            moved_piece_type = (
                moved_piece.piece_type if moved_piece is not None else None
            )
            move_candidates.append((tok, mid, is_check, moved_piece_type))

        # choose checking move if any
        checks = [mc for mc in move_candidates if mc[2]]
        if checks:
            had_check += 1
            # prefer checks delivered by a queen when available
            queen_checks = [mc for mc in checks if mc[3] == chess.QUEEN]
            if queen_checks:
                chosen_tok, chosen_id, _c, _pt = random.choice(queen_checks)
            else:
                # random: pick one checking move uniformly at random
                chosen_tok, chosen_id, _c, _pt = random.choice(checks)
        else:
            # fallback: pick smallest legal move id
            if move_candidates:
                # move_candidates elements are (tok, mid, is_check, moved_piece_type)
                chosen_tok, chosen_id, _c, _pt = min(
                    move_candidates, key=lambda t: t[1]
                )
            else:
                # no legal moves (shouldn't happen in mate-in-1 dataset)
                chosen_tok, chosen_id = None, None

        is_correct = chosen_id == int(y)
        if is_correct:
            correct += 1

        results.append(
            {
                "index": i,
                "puzzle_id": pid,
                "true_move_id": int(y),
                "chosen_move_id": int(chosen_id) if chosen_id is not None else None,
                "chosen_move_token": chosen_tok,
                "correct": bool(is_correct),
                "had_check_available": bool(len(checks) > 0),
            }
        )

    acc = correct / N if N else 0.0
    summary = {
        "val_file": val_file,
        "N": N,
        "accuracy": acc,
        "had_check_pct": had_check / N if N else 0.0,
    }

    out = {"summary": summary, "examples": results}
    with open(out_json, "w") as f:
        json.dump(out, f, indent=2)

    print("Saved baseline results to", out_json)
    print("Summary:", summary)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--val_file", type=str, default="data/mate_in_1_val.npz")
    p.add_argument("--out", type=str, default="check_baseline_results.json")
    args = p.parse_args()
    evaluate(args.val_file, args.out)
