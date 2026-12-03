#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SakuraReversi local GUI
=======================

A small tkinter board that talks to the real Botzone-mode engine:

    python reversi_gui.py --engine SakuraReversi.exe

The engine is driven through exactly the same stdin/stdout JSON protocol used
on Botzone, so this is also a practical protocol tester.  The GUI never links
to the engine internals.

Controls:
    * click an empty square to move
    * New game / Undo / Resign
    * choose black or white, and thinking time in ms
"""

import argparse
import json
import math
import os
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

BLACK = 1
WHITE = -1
EMPTY = 0
DIRS = ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1))


def other(color):
    return -color


class Game:
    def __init__(self):
        self.reset()

    def reset(self):
        self.board = [[EMPTY for _ in range(8)] for _ in range(8)]
        self.board[3][3] = WHITE
        self.board[4][4] = WHITE
        self.board[3][4] = BLACK
        self.board[4][3] = BLACK
        self.turn = BLACK
        self.history = []

    def inside(self, x, y):
        return 0 <= x < 8 and 0 <= y < 8

    def flips(self, x, y, color):
        if not self.inside(x, y) or self.board[x][y] != EMPTY:
            return []
        out = []
        for dx, dy in DIRS:
            i, j = x + dx, y + dy
            run = []
            while self.inside(i, j) and self.board[i][j] == other(color):
                run.append((i, j))
                i += dx
                j += dy
            if run and self.inside(i, j) and self.board[i][j] == color:
                out.extend(run)
        return out

    def legal_moves(self, color):
        moves = []
        for x in range(8):
            for y in range(8):
                if self.board[x][y] == EMPTY and self.flips(x, y, color):
                    moves.append((x, y))
        return moves

    def has_move(self, color):
        return bool(self.legal_moves(color))

    def _apply_raw(self, x, y, color, flips):
        self.board[x][y] = color
        for i, j in flips:
            self.board[i][j] = color

    def apply(self, x, y, color):
        flips = self.flips(x, y, color)
        if not flips:
            return False
        self._apply_raw(x, y, color, flips)
        self.history.append({"color": color, "x": x, "y": y,
                             "flips": list(flips)})
        self.turn = other(color)
        return True

    def pass_turn(self, color):
        self.history.append({"color": color, "x": -1, "y": -1, "flips": []})
        self.turn = other(color)

    def rebuild(self):
        history = list(self.history)
        self.board = [[EMPTY for _ in range(8)] for _ in range(8)]
        self.board[3][3] = WHITE
        self.board[4][4] = WHITE
        self.board[3][4] = BLACK
        self.board[4][3] = BLACK
        for h in history:
            if h["x"] >= 0:
                color = h["color"]
                flips = self.flips(h["x"], h["y"], color)
                self._apply_raw(h["x"], h["y"], color, flips)
        self.history = history
        self.turn = other(history[-1]["color"]) if history else BLACK

    def undo(self):
        if not self.history:
            return False
        self.history = self.history[:-2] if len(self.history) >= 2 else []
        self.rebuild()
        return True

    def moves_of(self, color):
        return [(h["x"], h["y"]) for h in self.history if h["color"] == color]

    def last_move(self):
        for h in reversed(self.history):
            if h["x"] >= 0:
                return h["x"], h["y"], h["color"]
        return None

    def score(self):
        black = sum(row.count(BLACK) for row in self.board)
        white = sum(row.count(WHITE) for row in self.board)
        return black, white

    def game_over(self):
        return not self.has_move(BLACK) and not self.has_move(WHITE)


class EngineClient:
    """One long-lived Botzone protocol process."""

    def __init__(self, path, time_ms, cwd, mode="play"):
        self.path = path
        self.time_ms = time_ms
        self.cwd = cwd
        self.mode = mode
        self.proc = None

    def start(self):
        if self.proc is not None and self.proc.poll() is None:
            return
        if not os.path.exists(self.path):
            raise FileNotFoundError(self.path)
        env = os.environ.copy()
        env["SAKURA_TIME_MS"] = str(self.time_ms)
        env["SAKURA_ANALYZE_MS"] = str(self.time_ms)
        env["SAKURA_ANALYZE_DEPTH"] = "6"
        creationflags = 0
        if os.name == "nt":
            creationflags = 0x08000000  # CREATE_NO_WINDOW
        args = [self.path]
        if self.mode == "analyze":
            args.append("--analyze")
        self.proc = subprocess.Popen(
            args,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
            cwd=self.cwd,
            env=env,
            creationflags=creationflags,
        )

    def _send(self, requests, responses):
        self.start()
        payload = {
            "requests": [{"x": x, "y": y} for x, y in requests],
            "responses": [{"x": x, "y": y} for x, y in responses],
        }
        self.proc.stdin.write(json.dumps(payload, separators=(",", ":")) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("engine closed stdout (crash or compile/runtime error)")
        return json.loads(line)

    def request(self, requests, responses):
        data = self._send(requests, responses)
        answer = data.get("response", data)
        return int(answer["x"]), int(answer["y"])

    def analyze(self, requests, responses):
        return self._send(requests, responses)

    def stop(self):
        proc = self.proc
        self.proc = None
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
        except Exception:
            pass


class ReversiGUI:
    CELL = 68
    MARGIN = 34
    SIZE = CELL * 8 + MARGIN * 2

    def __init__(self, root, engine_path, time_ms, human_color, analysis_ms=400):
        self.root = root
        self.root.title("SakuraReversi - 本地对弈")
        self.root.resizable(False, False)
        self.engine_path = tk.StringVar(value=engine_path)
        self.time_ms = tk.StringVar(value=str(time_ms))
        self.human_color = tk.IntVar(value=human_color)
        self.status = tk.StringVar(value="")
        self.score_text = tk.StringVar(value="")

        self.game = Game()
        self.client = None
        self.analysis_client = None
        self.analysis_ms = int(analysis_ms)
        self.busy = False
        self.game_over = False
        self.job_id = 0
        self.job_started = 0.0
        self.result_queue = queue.Queue()
        self.analysis_job = 0
        self.analysis_queue = queue.Queue()
        self.analysis_busy = False
        self.analysis_started = 0.0
        self.win_history = []

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.new_game()

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        main = ttk.Frame(self.root, padding=10)
        main.grid(row=0, column=0, sticky="nsew")

        self.canvas = tk.Canvas(
            main, width=self.SIZE, height=self.SIZE,
            bg="#2f6b3a", highlightthickness=0,
        )
        self.canvas.grid(row=0, column=0, padx=(0, 14))
        self.canvas.bind("<Button-1>", self.on_click)

        side = ttk.Frame(main)
        side.grid(row=0, column=1, sticky="n")
        row = 0

        ttk.Label(side, text="SakuraReversi", font=("Segoe UI", 16, "bold")).grid(
            row=row, column=0, columnspan=3, sticky="w", pady=(0, 10))
        row += 1

        ttk.Label(side, text="引擎").grid(row=row, column=0, sticky="w")
        ttk.Entry(side, textvariable=self.engine_path, width=30).grid(
            row=row, column=1, sticky="we", padx=4)
        ttk.Button(side, text="...", width=4, command=self.browse_engine).grid(
            row=row, column=2)
        row += 1

        ttk.Label(side, text="执子").grid(row=row, column=0, sticky="w", pady=(8, 0))
        color_box = ttk.Frame(side)
        color_box.grid(row=row, column=1, columnspan=2, sticky="w", pady=(8, 0))
        ttk.Radiobutton(color_box, text="黑（先手）", variable=self.human_color,
                        value=BLACK, command=self.new_game).grid(row=0, column=0)
        ttk.Radiobutton(color_box, text="白（后手）", variable=self.human_color,
                        value=WHITE, command=self.new_game).grid(row=0, column=1, padx=8)
        row += 1

        ttk.Label(side, text="思考时间(ms)").grid(row=row, column=0, sticky="w", pady=(8, 0))
        ttk.Spinbox(side, from_=50, to=5000, increment=50, width=8,
                    textvariable=self.time_ms).grid(row=row, column=1, sticky="w",
                                                    padx=4, pady=(8, 0))
        row += 1

        buttons = ttk.Frame(side)
        buttons.grid(row=row, column=0, columnspan=3, sticky="we", pady=12)
        ttk.Button(buttons, text="新局", command=self.new_game).grid(row=0, column=0, padx=3)
        ttk.Button(buttons, text="悔棋", command=self.undo).grid(row=0, column=1, padx=3)
        ttk.Button(buttons, text="认输", command=self.resign).grid(row=0, column=2, padx=3)
        row += 1

        ttk.Label(side, textvariable=self.status, font=("Segoe UI", 11, "bold"),
                  foreground="#1b5e20").grid(row=row, column=0, columnspan=3,
                                             sticky="w", pady=(4, 2))
        row += 1
        ttk.Label(side, textvariable=self.score_text).grid(
            row=row, column=0, columnspan=3, sticky="w")
        row += 1

        ttk.Label(side, text="对局记录").grid(row=row, column=0, columnspan=3,
                                             sticky="w", pady=(12, 3))
        row += 1
        self.log = tk.Text(side, width=38, height=15, state="disabled",
                           font=("Consolas", 9), wrap="none")
        self.log.grid(row=row, column=0, columnspan=3, sticky="nsew")
        row += 1

        ttk.Label(side, text="提示：点击棋盘落子；无子可下会自动 PASS。",
                  foreground="#666").grid(row=row, column=0, columnspan=3,
                                          sticky="w", pady=(8, 0))

        self.chart = tk.Canvas(main, width=900, height=190, bg="#fbfbf5",
                               highlightthickness=1, highlightbackground="#c8c8c0")
        self.chart.grid(row=1, column=0, columnspan=2, sticky="we", pady=(10, 0))

    def browse_engine(self):
        path = filedialog.askopenfilename(
            title="选择 SakuraReversi 引擎",
            filetypes=[("Executable", "*.exe"), ("All files", "*.*")],
        )
        if path:
            self.engine_path.set(path)

    # -------------------------------------------------------------- rendering
    def draw(self):
        c = self.canvas
        c.delete("all")
        m, cell = self.MARGIN, self.CELL
        c.create_rectangle(0, 0, self.SIZE, self.SIZE, fill="#2f6b3a", outline="")
        for i in range(9):
            x0 = m + i * cell
            y0 = m + i * cell
            c.create_line(m, y0, m + 8 * cell, y0, fill="#173d22", width=2)
            c.create_line(x0, m, x0, m + 8 * cell, fill="#173d22", width=2)

        # coordinate letters/numbers
        for i in range(8):
            c.create_text(m + i * cell + cell // 2, 15,
                          text=chr(ord("A") + i), fill="#d8e8d8",
                          font=("Segoe UI", 8))
            c.create_text(15, m + i * cell + cell // 2,
                          text=str(i + 1), fill="#d8e8d8",
                          font=("Segoe UI", 8))

        legal = set()
        if (not self.busy and not self.game_over
                and self.game.turn == self.human_color.get()):
            legal = set(self.game.legal_moves(self.human_color.get()))

        for x in range(8):
            for y in range(8):
                cx = m + x * cell + cell // 2
                cy = m + y * cell + cell // 2
                stone = self.game.board[x][y]
                if stone == BLACK:
                    c.create_oval(cx - 26, cy - 24, cx + 26, cy + 28,
                                  fill="#111", outline="")
                    c.create_oval(cx - 25, cy - 25, cx + 25, cy + 25,
                                  fill="#1b1b1b", outline="#000")
                elif stone == WHITE:
                    c.create_oval(cx - 26, cy - 24, cx + 26, cy + 28,
                                  fill="#aaa", outline="")
                    c.create_oval(cx - 25, cy - 25, cx + 25, cy + 25,
                                  fill="#f4f4f0", outline="#bfbfb8")
                elif (x, y) in legal:
                    c.create_oval(cx - 6, cy - 6, cx + 6, cy + 6,
                                  fill="#b7e1b0", outline="")

        last = self.game.last_move()
        if last:
            x, y, _ = last
            cx = m + x * cell + cell // 2
            cy = m + y * cell + cell // 2
            c.create_oval(cx - 29, cy - 29, cx + 29, cy + 29,
                          outline="#ffd54f", width=3)

        black, white = self.game.score()
        self.score_text.set(f"黑 {black}  :  白 {white}")

    def draw_chart(self):
        c = self.chart
        c.delete("all")
        w, h = 900, 190
        left, right, top, bottom = 58, 22, 28, 30
        x0, x1 = left, w - right
        y0, y1 = top, h - bottom

        c.create_text(left, 12, text="人类胜率曲线（引擎分析）", anchor="w",
                      fill="#333", font=("Segoe UI", 10, "bold"))
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            y = y1 - frac * (y1 - y0)
            dash = (4, 4) if frac == 0.5 else None
            c.create_line(x0, y, x1, y, fill="#deded6",
                          dash=dash if dash else ())
            c.create_text(x0 - 8, y, text=f"{int(frac * 100)}%", anchor="e",
                          fill="#777", font=("Segoe UI", 8))
        c.create_line(x0, y0, x0, y1, fill="#999")
        c.create_line(x0, y1, x1, y1, fill="#999")
        c.create_text((x0 + x1) / 2, h - 10, text="手数", fill="#777",
                      font=("Segoe UI", 8))

        hist = self.win_history[-120:]
        if not hist:
            c.create_text((x0 + x1) / 2, (y0 + y1) / 2,
                          text="等待引擎分析当前局面…", fill="#999",
                          font=("Segoe UI", 10))
            return

        max_ply = max(8, max(int(p["ply"]) for p in hist))
        pts = []
        for p in hist:
            x = x0 + (max(0.0, min(1.0, p["ply"] / max_ply))) * (x1 - x0)
            y = y1 - max(0.0, min(1.0, p["p"])) * (y1 - y0)
            pts.append((x, y, p))
        for i in range(1, len(pts)):
            c.create_line(pts[i - 1][0], pts[i - 1][1],
                          pts[i][0], pts[i][1], fill="#1976d2", width=2)
        for x, y, p in pts:
            color = "#2e7d32" if p["p"] >= 0.5 else "#c62828"
            c.create_oval(x - 4, y - 4, x + 4, y + 4,
                          fill=color, outline="white", width=1)
        last = pts[-1]
        c.create_text(last[0] + 8, last[1] - 10,
                      text=f"{last[2]['p'] * 100:.1f}%",
                      anchor="w", fill="#1976d2",
                      font=("Segoe UI", 9, "bold"))

    def set_status(self, text):
        self.status.set(text)
        self.root.update_idletasks()

    def write_log(self, text):
        self.log.configure(state="normal")
        self.log.insert("end", text + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    # --------------------------------------------------------------- actions
    def engine_time(self):
        try:
            return max(50, min(5000, int(float(self.time_ms.get()))))
        except Exception:
            return 800

    def new_game(self):
        self.cancel_engine()
        self.game.reset()
        self.game_over = False
        self.busy = False
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")
        self.write_log("新局开始")
        self.win_history = []
        self.draw_chart()
        path = os.path.abspath(self.engine_path.get())
        cwd = os.path.dirname(os.path.abspath(__file__))
        self.client = EngineClient(path, self.engine_time(), cwd, mode="play")
        self.analysis_client = EngineClient(path, self.analysis_ms, cwd, mode="analyze")
        self.draw()
        self.analyze_position("开局")
        if self.human_color.get() == BLACK:
            self.set_status("轮到你（黑）")
        else:
            self.set_status("引擎执黑，思考中…")
            self.request_engine()

    def undo(self):
        if self.busy:
            return
        if not self.game.undo():
            return
        self.game_over = False
        self.analysis_job += 1
        self.win_history = [h for h in self.win_history
                            if h["ply"] <= len(self.game.history)]
        self.write_log("悔棋")
        self.draw()
        self.draw_chart()
        self.after_undo()

    def after_undo(self):
        if self.game.game_over():
            self.finish()
            return
        if self.game.turn == self.human_color.get():
            self.set_status("轮到你")
            self.analyze_position(f"第{len(self.game.history)}手")
            self.draw()
        else:
            self.set_status("引擎思考中…")
            self.request_engine()

    def resign(self):
        if self.game_over:
            return
        self.cancel_engine()
        self.game_over = True
        self.busy = False
        self.analysis_job += 1
        self.win_history = [h for h in self.win_history
                            if h["ply"] < len(self.game.history)]
        self.win_history.append({"ply": len(self.game.history),
                                 "p": 0.0, "label": "认输"})
        self.write_log("你认输了")
        self.set_status("你认输了")
        self.draw()
        self.draw_chart()

    # ---------------------------------------------------------- engine turn
    def request_engine(self):
        engine_color = other(self.human_color.get())
        human_moves = self.game.moves_of(self.human_color.get())
        engine_moves = self.game.moves_of(engine_color)

        if engine_color == BLACK:
            requests = [(-1, -1)] + human_moves
            responses = engine_moves
        else:
            requests = human_moves
            responses = engine_moves

        self.busy = True
        self.job_id += 1
        job_id = self.job_id
        self.job_started = time.time()
        self.set_status("引擎思考中…")
        self.draw()

        client = self.client
        def work():
            try:
                x, y = client.request(requests, responses)
                self.result_queue.put((job_id, "ok", (x, y)))
            except Exception as exc:
                self.result_queue.put((job_id, "err", str(exc)))

        threading.Thread(target=work, daemon=True).start()
        self.root.after(50, self.poll_engine)

    def poll_engine(self):
        try:
            job_id, kind, payload = self.result_queue.get_nowait()
        except queue.Empty:
            if self.busy:
                if time.time() - self.job_started > self.engine_time() / 1000.0 + 8.0:
                    self.cancel_engine()
                    self.busy = False
                    self.set_status("引擎超时")
                    messagebox.showerror("引擎超时", "引擎超过预期时间没有返回。")
                    self.draw()
                else:
                    self.root.after(50, self.poll_engine)
            return

        if job_id != self.job_id:
            return
        if not self.busy:
            return

        self.busy = False
        if kind == "err":
            self.set_status("引擎错误")
            messagebox.showerror("引擎错误", payload)
            self.draw()
            return

        x, y = payload
        engine_color = other(self.human_color.get())
        if x == -1:
            if self.game.has_move(engine_color):
                self.set_status("引擎非法 PASS")
                messagebox.showerror("协议错误", "引擎在仍有合法着法时返回了 PASS。")
                self.draw()
                return
            self.game.pass_turn(engine_color)
            self.write_log(f"{self.color_name(engine_color)} PASS")
        else:
            if (x, y) not in self.game.legal_moves(engine_color):
                self.set_status("引擎非法着法")
                messagebox.showerror("协议错误", f"引擎返回了非法着法 ({x},{y})。")
                self.draw()
                return
            self.game.apply(x, y, engine_color)
            self.write_log(f"{self.color_name(engine_color)} {self.coord(x, y)}")

        self.after_action()

    # ------------------------------------------------------------ human turn
    def on_click(self, event):
        if self.busy or self.game_over:
            return
        human = self.human_color.get()
        if self.game.turn != human:
            return
        x = (event.x - self.MARGIN) // self.CELL
        y = (event.y - self.MARGIN) // self.CELL
        if not (0 <= x < 8 and 0 <= y < 8):
            return
        if (x, y) not in self.game.legal_moves(human):
            self.root.bell()
            return
        self.game.apply(x, y, human)
        self.write_log(f"{self.color_name(human)} {self.coord(x, y)}")
        self.after_action()

    def after_action(self):
        if self.game.game_over():
            self.finish()
            return

        human = self.human_color.get()
        engine = other(human)

        if self.game.turn == human:
            if not self.game.has_move(human):
                self.game.pass_turn(human)
                self.write_log("你无子可下，自动 PASS")
                if self.game.game_over():
                    self.finish()
                else:
                    self.set_status("引擎思考中…")
                    self.request_engine()
            else:
                self.set_status("轮到你")
                self.analyze_position(f"第{len(self.game.history)}手")
                self.draw()
        else:
            if not self.game.has_move(engine):
                self.game.pass_turn(engine)
                self.write_log("引擎无子可下，PASS")
                if self.game.game_over():
                    self.finish()
                else:
                    self.set_status("轮到你")
                    self.analyze_position(f"第{len(self.game.history)}手")
                    self.draw()
            else:
                self.set_status("引擎思考中…")
                self.request_engine()

    def finish(self):
        self.game_over = True
        self.busy = False
        self.analysis_job += 1
        black, white = self.game.score()
        if black > white:
            result = "黑胜"
        elif white > black:
            result = "白胜"
        else:
            result = "平局"
        human = self.human_color.get()
        if black == white:
            p_final = 0.5
        elif (black > white) == (human == BLACK):
            p_final = 1.0
        else:
            p_final = 0.0
        self.win_history = [h for h in self.win_history
                            if h["ply"] < len(self.game.history)]
        self.win_history.append({"ply": len(self.game.history),
                                 "p": p_final, "label": "终局"})
        self.write_log(f"终局：黑 {black} - 白 {white}，{result}")
        self.set_status(f"游戏结束：{result}（黑 {black} / 白 {white}）")
        self.draw()
        self.draw_chart()

    # ------------------------------------------------------------- analysis
    def analyze_position(self, label=""):
        client = self.analysis_client
        if client is None or self.analysis_busy:
            return
        side = self.game.turn
        black_moves = self.game.moves_of(BLACK)
        white_moves = self.game.moves_of(WHITE)
        if side == BLACK:
            requests = [(-1, -1)] + white_moves
            responses = black_moves
        else:
            requests = black_moves
            responses = white_moves

        self.analysis_job += 1
        job_id = self.analysis_job
        self.analysis_busy = True
        self.analysis_started = time.time()
        ply = len(self.game.history)

        def work():
            try:
                data = client.analyze(requests, responses)
                self.analysis_queue.put((job_id, data, side, ply, label))
            except Exception:
                self.analysis_queue.put((job_id, None, side, ply, label))

        threading.Thread(target=work, daemon=True).start()
        self.root.after(50, self.poll_analysis)

    def poll_analysis(self):
        try:
            job_id, data, side, ply, label = self.analysis_queue.get_nowait()
        except queue.Empty:
            if self.analysis_busy:
                if time.time() - self.analysis_started > self.analysis_ms / 1000.0 + 6.0:
                    self.analysis_job += 1
                    self.analysis_busy = False
                    if self.analysis_client is not None:
                        self.analysis_client.stop()
                    return
                self.root.after(50, self.poll_analysis)
            return

        if job_id != self.analysis_job:
            self.analysis_busy = False
            return

        self.analysis_busy = False
        if not data or not data.get("moves"):
            return
        try:
            best = max(data["moves"], key=lambda m: int(m["score"]))
            score = int(best["score"])
        except Exception:
            return

        # Scores are logits * 1000 from the side-to-move's point of view.
        logit = max(-60.0, min(60.0, score / 1000.0))
        p_side = 1.0 / (1.0 + math.exp(-logit))
        human = self.human_color.get()
        p_human = p_side if side == human else 1.0 - p_side

        point = {"ply": ply, "p": p_human, "label": label}
        self.win_history = [h for h in self.win_history if h["ply"] < ply]
        self.win_history.append(point)
        self.draw_chart()

    # --------------------------------------------------------------- helpers
    def cancel_engine(self):
        self.job_id += 1
        self.analysis_job += 1
        self.busy = False
        self.analysis_busy = False
        if self.client is not None:
            self.client.stop()
        if self.analysis_client is not None:
            self.analysis_client.stop()
        self.client = None
        self.analysis_client = None

    def color_name(self, color):
        return "黑" if color == BLACK else "白"

    def coord(self, x, y):
        return f"{chr(ord('A') + x)}{y + 1}"

    def on_close(self):
        self.cancel_engine()
        self.root.destroy()


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    default_engine = os.path.join(here, "uploads", "SakuraReversi-198900-analyze.exe")
    if not os.path.exists(default_engine):
        default_engine = os.path.join(here, "uploads", "SakuraReversi-185700-analyze.exe")
    if not os.path.exists(default_engine):
        default_engine = os.path.join(here, "uploads", "SakuraReversi-66000-analyze.exe")
    if not os.path.exists(default_engine):
        default_engine = os.path.join(here, "uploads", "SakuraReversi-66000.exe")
    if not os.path.exists(default_engine):
        default_engine = os.path.join(here, "SakuraReversi.exe")
    ap = argparse.ArgumentParser(description="SakuraReversi local GUI")
    ap.add_argument("--engine", default=default_engine)
    ap.add_argument("--time-ms", type=int, default=800)
    ap.add_argument("--analysis-ms", type=int, default=400,
                    help="per-position analysis budget for the win-rate curve")
    ap.add_argument("--human", choices=("black", "white"), default="black")
    ap.add_argument("--smoke", action="store_true",
                    help="open the window for one second and exit (CI smoke test)")
    args = ap.parse_args()

    root = tk.Tk()
    gui = ReversiGUI(root, args.engine, args.time_ms,
                     BLACK if args.human == "black" else WHITE,
                     analysis_ms=args.analysis_ms)
    if args.smoke:
        root.after(1200, gui.on_close)
    root.mainloop()


if __name__ == "__main__":
    main()

