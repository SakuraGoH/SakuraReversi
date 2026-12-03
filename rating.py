#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SakuraReversi rating games / Elo table
=====================================

A small, self-contained Elo calculator for the model snapshots produced by
train.py.  It uses the standard Elo expectation

    E = 1 / (1 + 10 ** ((Rb - Ra) / 400))
    R' = R + K * (S - E)

with the Random player fixed at 0.  Every model name is expected to be

    SakuraReversi-<cumulative training games>

Usage (normally called automatically by train.py):

    python rating.py --engine SakuraReversi.exe --models-dir work/models \
        --elo work/elo.csv --state work/elo_state.json

It writes:
    elo.csv           model,elo
    elo_detail.csv    model,elo,games,wins,losses,draws,ci
    elo_history.csv   one row per rating check
    elo_summary.json  latest best model / Elo
"""

import argparse
import itertools
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

RANDOM = "Random"
MODEL_RE = re.compile(r"^SakuraReversi-(\d+)$")


@dataclass(frozen=True)
class Pair:
    a: str
    b: str
    games: int


def parse_model_name(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    m = MODEL_RE.match(stem)
    if not m:
        return None
    return stem, int(m.group(1))


def discover_models(models_dir):
    out = []
    for name in os.listdir(models_dir):
        if not name.endswith(".srw"):
            continue
        parsed = parse_model_name(name)
        if parsed:
            out.append(parsed)
    out.sort(key=lambda x: x[1])
    return out


def parse_match_output(text):
    vals = {}
    for part in text.split():
        if "=" in part:
            k, v = part.split("=", 1)
            try:
                vals[k] = int(v)
            except ValueError:
                pass
    aw = vals.get("a_wins")
    bw = vals.get("b_wins")
    dr = vals.get("draws")
    if aw is None or bw is None or dr is None:
        raise RuntimeError(f"cannot parse match result: {text!r}")
    return aw, bw, dr


def run_match(engine, a, b, games, time_ms, seed, out_path):
    cmd = [engine, "--match", "--games", str(games), "--time-ms", str(time_ms),
           "--seed", str(seed), "--opening-random", "4",
           "--weights-a", a, "--out", out_path]
    if b == RANDOM:
        cmd.append("--random-b")
    else:
        cmd += ["--weights-b", b]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"match failed: {' '.join(cmd)}\n{p.stderr[-1500:]}")
    aw, bw, dr = parse_match_output(p.stdout.strip())
    try:
        os.remove(out_path)
    except OSError:
        pass
    return aw, bw, dr


def load_state(path):
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {"ratings": {}, "stats": {}, "check": 0}


def save_state(path, state):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def write_tables(elo_path, detail_path, state, models, check, rated_games):
    ratings = state["ratings"]
    stats = state.get("stats", {})
    ordered = sorted(models, key=lambda x: x[1])

    with open(elo_path, "w", newline="", encoding="utf-8") as f:
        f.write("model,elo\n")
        f.write(f"{RANDOM},0.0\n")
        for name, _games in ordered:
            f.write(f"{name},{ratings.get(name, 1000.0):.1f}\n")

    with open(detail_path, "w", newline="", encoding="utf-8") as f:
        f.write("model,elo,games,wins,losses,draws,ci\n")
        for name, _games in ordered:
            st = stats.get(name, {})
            n = int(st.get("games", 0))
            ci = 400.0 / max(1.0, (n ** 0.5))
            f.write(f"{name},{ratings.get(name, 1000.0):.1f},{n},"
                    f"{st.get('wins',0)},{st.get('losses',0)},{st.get('draws',0)},"
                    f"{ci:.1f}\n")
        f.write(f"{RANDOM},0.0,0,0,0,0,0.0\n")

    best_name = max(ordered, key=lambda x: ratings.get(x[0], 1000.0))[0] if ordered else ""
    best_elo = ratings.get(best_name, 1000.0) if best_name else 0.0
    summary = {
        "check": check,
        "best_model": best_name,
        "best_elo": round(best_elo, 2),
        "rated_games": rated_games,
        "models": len(ordered),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    return summary


def main():
    ap = argparse.ArgumentParser(description="SakuraReversi rating games / Elo")
    ap.add_argument("--engine", default="SakuraReversi.exe")
    ap.add_argument("--models-dir", default="work/models")
    ap.add_argument("--elo", default="work/elo.csv")
    ap.add_argument("--detail", default="work/elo_detail.csv")
    ap.add_argument("--history", default="work/elo_history.csv")
    ap.add_argument("--state", default="work/elo_state.json")
    ap.add_argument("--summary", default="work/elo_summary.json")
    ap.add_argument("--games", type=int, default=50,
                    help="games per model-vs-model pairing")
    ap.add_argument("--anchor-games", type=int, default=80,
                    help="games of each top model vs Random")
    ap.add_argument("--time-ms", type=int, default=25)
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--top-k", type=int, default=4)
    ap.add_argument("--k-factor", type=float, default=12.0)
    ap.add_argument("--seed", type=int, default=20261128)
    args = ap.parse_args()

    engine = os.path.abspath(args.engine)
    models = discover_models(args.models_dir)
    if not models:
        raise SystemExit(f"no SakuraReversi-<games>.srw in {args.models_dir}")

    state = load_state(args.state)
    ratings = state.setdefault("ratings", {})
    stats = state.setdefault("stats", {})
    check = int(state.get("check", 0)) + 1

    # New models start at the current top rating.  Random is fixed at 0.
    base = max([ratings.get(m, 1000.0) for m, _ in models] + [1000.0])
    for name, _games in models:
        if name not in ratings:
            ratings[name] = base
        stats.setdefault(name, {"games": 0, "wins": 0, "losses": 0, "draws": 0})

    names = [m for m, _ in models]
    path_by_name = {m: os.path.join(args.models_dir, m + ".srw") for m, _ in models}
    newest = max(models, key=lambda x: x[1])[0]
    top = sorted(names, key=lambda n: ratings.get(n, 1000.0), reverse=True)[:max(1, args.top_k)]
    if newest not in top:
        top.append(newest)

    pairs = {}

    def add(a, b, games):
        if a == b:
            return
        key = tuple(sorted((a, b)))
        old = pairs.get(key)
        if old is None or old.games < games:
            pairs[key] = Pair(a, b, max(4, int(games)))

    add(newest, RANDOM, args.anchor_games)
    for m in top:
        if m != newest:
            add(newest, m, args.games)
    for m in top:
        add(m, RANDOM, max(20, args.anchor_games // 2))
    for a, b in itertools.combinations(top, 2):
        add(a, b, args.games)

    jobs = []
    tmpdir = tempfile.mkdtemp(prefix="sakura_rating_")
    try:
        for idx, pair in enumerate(pairs.values()):
            out = os.path.join(tmpdir, f"m_{idx:03d}.txt")
            jobs.append((pair, out))
        print(f"[rating] check {check}: {len(jobs)} pairings, "
              f"{sum(p.games for p, _ in jobs)} games, {args.time_ms} ms/move", flush=True)

        results = []
        with ThreadPoolExecutor(max_workers=max(1, args.parallel)) as ex:
            fut = {}
            for idx, (pair, out) in enumerate(jobs):
                pa = path_by_name[pair.a]
                pb = RANDOM if pair.b == RANDOM else path_by_name[pair.b]
                fut[ex.submit(run_match, engine, pa, pb, pair.games,
                              args.time_ms, args.seed + check * 100003 + idx, out)] = pair
            for f in as_completed(fut):
                pair = fut[f]
                try:
                    aw, bw, dr = f.result()
                except Exception as exc:
                    print(f"[rating] pairing failed: {exc}", file=sys.stderr, flush=True)
                    continue
                results.append((pair, aw, bw, dr))
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    # Batch Elo update: compute all deltas from the ratings at the start of
    # the check, then apply them together.  This avoids pair-order effects.
    deltas = {n: 0.0 for n in names}
    rated_games = 0
    for pair, aw, bw, dr in results:
        n = aw + bw + dr
        if n <= 0:
            continue
        rated_games += n
        sa = (aw + 0.5 * dr) / n
        ra = ratings.get(pair.a, 1000.0)
        rb = 0.0 if pair.b == RANDOM else ratings.get(pair.b, 1000.0)
        ea = 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))
        delta = args.k_factor * n * (sa - ea)
        delta = max(-250.0, min(250.0, delta))
        deltas[pair.a] = deltas.get(pair.a, 0.0) + delta
        if pair.b != RANDOM:
            deltas[pair.b] = deltas.get(pair.b, 0.0) - delta

        sa_stats = stats.setdefault(pair.a, {"games": 0, "wins": 0, "losses": 0, "draws": 0})
        sa_stats["games"] += n
        sa_stats["wins"] += aw
        sa_stats["losses"] += bw
        sa_stats["draws"] += dr
        if pair.b != RANDOM:
            sb = stats.setdefault(pair.b, {"games": 0, "wins": 0, "losses": 0, "draws": 0})
            sb["games"] += n
            sb["wins"] += bw
            sb["losses"] += aw
            sb["draws"] += dr

    for name, d in deltas.items():
        ratings[name] = ratings.get(name, 1000.0) + d

    state["check"] = check
    save_state(args.state, state)

    summary = write_tables(args.elo, args.detail, state, models, check, rated_games)
    os.makedirs(os.path.dirname(os.path.abspath(args.summary)), exist_ok=True)
    with open(args.summary, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    header = not os.path.exists(args.history)
    with open(args.history, "a", newline="", encoding="utf-8") as f:
        if header:
            f.write("check,timestamp,best_model,best_elo,rated_games\n")
        f.write(f"{check},{summary['timestamp']},{summary['best_model']},"
                f"{summary['best_elo']},{rated_games}\n")

    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
