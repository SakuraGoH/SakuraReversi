#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SakuraReversi weight-quality watcher
====================================

Every 10 minutes (configurable), checks the newest promoted weight against:

  * Random                 (absolute strength floor)
  * the current Elo champion (relative strength)
  * the fixed 8000-game seed (long-term trend)
  * a 200 ms search sanity benchmark (depth/nodes)

It writes quality.csv / quality_latest.json / quality.log / quality_alerts.log.
The check is intentionally small (2 match processes, 20 ms/move) and runs at
BelowNormal priority so it does not disturb the 10-process training loop.

Usage:
    python quality_check.py --workdir work_run1 --once
    python quality_check.py --workdir work_run1 --interval 600
"""

import argparse
import csv
import ctypes
import json
import math
import os
import re
import sys
import tempfile
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed

from rating import RANDOM, run_match

VERSION = 1
NAME_RE = re.compile(r"^SakuraReversi-(\d+)\.srw$")


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)


def set_priority(kind):
    if os.name != "nt":
        return
    classes = {
        "normal": 0x00000020,  # NORMAL_PRIORITY_CLASS
        "below": 0x00004000,   # BELOW_NORMAL_PRIORITY_CLASS
        "idle": 0x00000040,    # IDLE_PRIORITY_CLASS
    }
    try:
        ctypes.windll.kernel32.SetPriorityClass(
            ctypes.c_void_p(-1), classes.get(kind, 0x00000020))
    except Exception:
        pass


def read_json(path, default=None):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def write_json_atomic(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def model_games(path):
    m = NAME_RE.match(os.path.basename(path))
    return int(m.group(1)) if m else -1


def discover_models(models_dir):
    out = []
    try:
        for name in os.listdir(models_dir):
            if NAME_RE.match(name):
                path = os.path.join(models_dir, name)
                if os.path.getsize(path) >= 30000:
                    out.append((model_games(path), path))
    except OSError:
        pass
    out.sort()
    return out


def read_elo(path):
    ratings = {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                name = (row.get("model") or "").strip()
                if not name or name == RANDOM:
                    continue
                try:
                    ratings[name] = float(row.get("elo", 0))
                except ValueError:
                    pass
    except OSError:
        pass
    return ratings


def load_ratings(work, elo_path):
    # elo.csv is rewritten non-atomically by rating.py; elo_state.json is
    # written atomically.  Prefer the state file so a check that overlaps a
    # rating run never sees a half-written table.
    st = read_json(os.path.join(work, "elo_state.json"), {})
    ratings = st.get("ratings") if isinstance(st, dict) else None
    if isinstance(ratings, dict) and ratings:
        out = {}
        for k, v in ratings.items():
            if k == RANDOM:
                continue
            try:
                out[k] = float(v)
            except (TypeError, ValueError):
                pass
        if out:
            return out
    return read_elo(elo_path)


def last_train_iteration(log_path):
    iteration = 0
    try:
        with open(log_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("event") in ("train_gate", "bootstrap", "converged"):
                    try:
                        iteration = max(iteration, int(row.get("iteration", 0)))
                    except ValueError:
                        pass
    except OSError:
        pass
    return iteration


def run_bench(engine, weights, time_ms):
    cmd = [engine, "--bench", "--weights", weights, "--time-ms", str(time_ms)]
    try:
        p = subprocess_run(cmd)
    except Exception as exc:
        return {"depth": 0, "nodes": 0, "score": 0, "error": str(exc)}
    text = (p.stdout or "") + "\n" + (p.stderr or "")
    depth = re.search(r"depth=(-?\d+)", text)
    nodes = re.search(r"nodes=(\d+)", text)
    score = re.search(r"score=(-?\d+)", text)
    return {
        "depth": int(depth.group(1)) if depth else 0,
        "nodes": int(nodes.group(1)) if nodes else 0,
        "score": int(score.group(1)) if score else 0,
        "error": "" if p.returncode == 0 else f"bench rc={p.returncode}",
    }


def subprocess_run(cmd):
    import subprocess
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def elo_from_score(p):
    p = min(0.999, max(0.001, float(p)))
    return 400.0 * math.log10(p / (1.0 - p))


def check_once(args):
    engine = os.path.abspath(args.engine)
    work = os.path.abspath(args.workdir)
    models_dir = os.path.join(work, "models")
    elo_csv = os.path.join(work, "elo.csv")
    quality_csv = os.path.join(work, "quality.csv")
    quality_latest = os.path.join(work, "quality_latest.json")
    quality_log = os.path.join(work, "quality.log")
    alerts_log = os.path.join(work, "quality_alerts.log")
    log_csv = os.path.join(work, "log.csv")
    state_path = os.path.join(work, "state.json")
    train_log = os.path.join(work, "train.log")

    if not os.path.exists(engine):
        raise RuntimeError(f"engine not found: {engine}")
    models = discover_models(models_dir)
    if not models:
        raise RuntimeError(f"no SakuraReversi-<games>.srw in {models_dir}")

    latest_games, latest_path = models[-1]
    latest_name = os.path.basename(latest_path)[:-4]
    ratings = load_ratings(work, elo_csv)
    others = [(g, p) for g, p in models if p != latest_path]
    champion_path = None
    champion_name = None
    champion_score = None
    if others:
        champion_path = max(others, key=lambda x: ratings.get(os.path.basename(x[1])[:-4], -1e9))[1]
        champion_name = os.path.basename(champion_path)[:-4]
    anchor_path = os.path.join(models_dir, "SakuraReversi-8000.srw")
    if not os.path.exists(anchor_path) or anchor_path == latest_path:
        anchor_path = others[0][1] if others else None
    anchor_name = os.path.basename(anchor_path)[:-4] if anchor_path else ""

    state = read_json(state_path, {}) or {}
    iteration = last_train_iteration(log_csv)
    cum_games = int(state.get("cum_games", latest_games))
    try:
        train_age = time.time() - os.path.getmtime(train_log)
    except OSError:
        train_age = 1e9

    log(f"check: model={latest_name} champion={champion_name or '-'} "
        f"anchor={anchor_name or '-'} (iteration {iteration})")

    tmpdir = tempfile.mkdtemp(prefix="sakura_quality_")
    jobs = {}
    try:
        jobs["random"] = ("random", latest_path, RANDOM, args.games_random)
        if champion_path and champion_path != latest_path:
            jobs["champion"] = ("champion", latest_path, champion_path, args.games_ref)
        if anchor_path and anchor_path != latest_path and anchor_path != champion_path:
            jobs["anchor"] = ("anchor", latest_path, anchor_path, args.games_ref)

        results = {}
        with ThreadPoolExecutor(max_workers=max(1, args.parallel)) as ex:
            fut = {}
            for idx, (key, a, b, games) in jobs.items():
                out = os.path.join(tmpdir, f"q_{idx}.txt")
                # rating.run_match wants an absolute model path and RANDOM.
                fut[ex.submit(run_match, engine, a, b, games, args.time_ms,
                              args.seed + iteration * 17 + idx.__hash__() % 10000, out)] = key
            for f in as_completed(fut):
                key = fut[f]
                try:
                    aw, bw, dr = f.result()
                    results[key] = (aw, bw, dr)
                except Exception as exc:
                    log(f"quality match {key} failed: {exc}")
                    results[key] = None
    finally:
        import shutil
        shutil.rmtree(tmpdir, ignore_errors=True)

    def score_of(key):
        r = results.get(key)
        if not r:
            return None
        aw, bw, dr = r
        n = aw + bw + dr
        return (aw + 0.5 * dr) / n if n else None

    random_score = score_of("random")
    champion_score = score_of("champion")
    anchor_score = score_of("anchor")
    bench = run_bench(engine, latest_path, args.bench_ms)
    depth = bench["depth"]
    nodes = bench["nodes"]

    prev = read_json(quality_latest, {}) or {}
    reasons = []
    alert = False
    warn = False

    if random_score is None:
        reasons.append("Random match failed")
        alert = True
    elif random_score < 0.85:
        reasons.append(f"Random score {random_score:.3f} < 0.85")
        alert = True
    elif random_score < 0.92:
        reasons.append(f"Random score {random_score:.3f} < 0.92")
        warn = True

    if depth < 8:
        reasons.append(f"search depth {depth} < 8")
        alert = True
    elif depth < 10:
        reasons.append(f"search depth {depth} < 10")
        warn = True

    if champion_score is not None:
        if champion_score < 0.38:
            reasons.append(f"score vs champion {champion_score:.3f} < 0.38")
            alert = True
        elif champion_score < 0.42:
            reasons.append(f"score vs champion {champion_score:.3f} < 0.42")
            warn = True

    if (prev.get("games_random", 0) >= 10
            and prev.get("random_score") is not None and random_score is not None):
        drop = float(prev["random_score"]) - random_score
        if drop > 0.08:
            reasons.append(f"Random score drop {drop:.3f} > 0.08")
            alert = True
        elif drop > 0.04:
            reasons.append(f"Random score drop {drop:.3f} > 0.04")
            warn = True
    if (prev.get("games_ref", 0) >= 10
            and prev.get("champion_score") is not None and champion_score is not None):
        drop = float(prev["champion_score"]) - champion_score
        if drop > 0.12:
            reasons.append(f"champion score drop {drop:.3f} > 0.12")
            alert = True
        elif drop > 0.06:
            reasons.append(f"champion score drop {drop:.3f} > 0.06")
            warn = True

    status = "ALERT" if alert else ("WARN" if warn else "OK")
    item = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "version": VERSION,
        "iteration": iteration,
        "cum_games": cum_games,
        "model": latest_name,
        "elo_table": ratings.get(latest_name),
        "games_random": args.games_random,
        "games_ref": args.games_ref,
        "random_score": None if random_score is None else round(random_score, 4),
        "elo_random": None if random_score is None else round(elo_from_score(random_score), 1),
        "champion": champion_name,
        "champion_score": None if champion_score is None else round(champion_score, 4),
        "anchor": anchor_name,
        "anchor_score": None if anchor_score is None else round(anchor_score, 4),
        "depth": depth,
        "nodes": nodes,
        "bench_score": bench.get("score", 0),
        "status": status,
        "reasons": reasons,
        "train_age_sec": int(train_age),
        "previous": {
            "time": prev.get("time"),
            "model": prev.get("model"),
            "games_random": prev.get("games_random"),
            "games_ref": prev.get("games_ref"),
            "random_score": prev.get("random_score"),
            "champion_score": prev.get("champion_score"),
        },
    }

    header = not os.path.exists(quality_csv)
    with open(quality_csv, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if header:
            w.writerow(["time", "iteration", "cum_games", "model", "elo_table",
                        "random_score", "elo_random", "champion", "champion_score",
                        "anchor", "anchor_score", "depth", "nodes", "status", "reasons"])
        w.writerow([item["time"], item["iteration"], item["cum_games"], item["model"],
                    item["elo_table"], item["random_score"], item["elo_random"],
                    item["champion"], item["champion_score"], item["anchor"],
                    item["anchor_score"], item["depth"], item["nodes"],
                    item["status"], "; ".join(item["reasons"])])

    write_json_atomic(quality_latest, item)

    with open(quality_log, "a", encoding="utf-8") as f:
        f.write(f"[{item['time']}] {item['status']} {item['model']} "
                f"random={item['random_score']} champ={item['champion_score']} "
                f"depth={item['depth']} elo={item['elo_table']} "
                f"{'; '.join(item['reasons'])}\n")
    if item["status"] != "OK":
        with open(alerts_log, "a", encoding="utf-8") as f:
            f.write(f"[{item['time']}] {item['status']} {item['model']}: "
                    f"{'; '.join(item['reasons'])}\n")

    log(f"quality {item['status']}: {latest_name} random={item['random_score']} "
        f"champ={item['champion_score']} depth={item['depth']} "
        f"elo={item['elo_table']}")
    return item, train_age


def pid_alive(pid):
    try:
        import psutil
        return psutil.pid_exists(pid)
    except Exception:
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False


def run_watch(args):
    set_priority(args.priority)
    work = os.path.abspath(args.workdir)
    pid_file = os.path.join(work, "quality_watch.pid")
    stop_file = os.path.join(work, "quality_stop")
    if os.path.exists(pid_file):
        try:
            old = int(open(pid_file).read().strip())
        except Exception:
            old = 0
        if old and pid_alive(old):
            log(f"watcher already running (pid {old}); exit")
            return 0
    with open(pid_file, "w", encoding="utf-8") as f:
        f.write(str(os.getpid()))

    started = time.time()
    log(f"watch start: interval={args.interval}s max_hours={args.max_hours}")
    try:
        while True:
            if os.path.exists(stop_file):
                log("stop file found; watcher exit")
                break
            if time.time() - started > args.max_hours * 3600.0:
                log("max-hours reached; watcher exit")
                break

            t0 = time.time()
            try:
                item, train_age = check_once(args)
            except Exception:
                log("quality check failed:\n" + traceback.format_exc())
                item, train_age = None, 0

            if train_age > args.idle_exit:
                log(f"training log idle for {train_age:.0f}s; final check done, watcher exit")
                break

            elapsed = time.time() - t0
            sleep = max(10.0, args.interval - elapsed)
            log(f"next check in {sleep:.0f}s")
            time.sleep(sleep)
    finally:
        try:
            if os.path.exists(pid_file):
                os.remove(pid_file)
        except OSError:
            pass
    return 0


def main():
    ap = argparse.ArgumentParser(description="SakuraReversi weight-quality watcher")
    ap.add_argument("--engine", default="SakuraReversi.exe")
    ap.add_argument("--workdir", default="work_run1")
    ap.add_argument("--interval", type=int, default=600)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--games-random", type=int, default=20)
    ap.add_argument("--games-ref", type=int, default=15)
    ap.add_argument("--time-ms", type=int, default=20)
    ap.add_argument("--parallel", type=int, default=1)
    ap.add_argument("--bench-ms", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261128)
    ap.add_argument("--max-hours", type=float, default=12.0)
    ap.add_argument("--idle-exit", type=int, default=1800)
    ap.add_argument("--priority", choices=("normal", "below", "idle"), default="normal",
                    help="process priority; below/idle can be starved by training")
    args = ap.parse_args()

    if not os.path.isabs(args.engine):
        args.engine = os.path.join(os.path.dirname(os.path.abspath(__file__)), args.engine)
    if args.once:
        set_priority(args.priority)
        item, _ = check_once(args)
        print(json.dumps(item, ensure_ascii=False, indent=2), flush=True)
        return 0
    return run_watch(args)


if __name__ == "__main__":
    sys.exit(main())
