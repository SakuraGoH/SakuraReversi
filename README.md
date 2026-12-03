# SakuraReversi

A single-file Othello / Reversi bot for [Botzone](https://botzone.org.cn/), written in C++17.

This repository is **code only**. The weights embedded in `SakuraReversi.cpp` are
**randomized placeholder weights**, not a trained model. They are deliberately
present so the file compiles and speaks the protocol, but they do not represent
the author's trained playing strength.

## Features

- Bitboard move generation and flipping
- Negamax / PVS alpha-beta search
- Iterative deepening with a hard time limit and a legal-move fallback
- Transposition table with depth-preferred replacement
- Aspiration windows, killer moves, history heuristic, LMR, ProbCut
- Exact endgame solver for small empty counts
- Linear pattern evaluator:
  - 3x3 corner pattern
  - edge pattern
  - diagonal pattern
  - 10 scalar features
- Botzone JSON protocol on stdin/stdout
- Local GUI, rating matches, self-play / match tools

## Build

### Windows / MSVC

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\build.ps1 `
  -Src .\SakuraReversi.cpp -Out .\SakuraReversi.exe
```

### g++

```bash
g++ -O2 -std=c++17 SakuraReversi.cpp -o SakuraReversi
```

## Botzone protocol

Default mode reads one JSON object per line and prints one response per line:

```text
{"requests":[{"x":-1,"y":-1}],"responses":[]}
{"response":{"x":2,"y":3}}
```

Upload only the `.cpp` file to Botzone.

## Local tools

```bash
# benchmark one position
./SakuraReversi.exe --bench --time-ms 1000

# self-play sample generation
./SakuraReversi.exe --gen-selfplay --games 100 --out sp.bin --time-ms 10

# match two weight files
./SakuraReversi.exe --match --games 100 --time-ms 50 \
  --weights-a a.srw --weights-b b.srw
```

GUI:

```powershell
python reversi_gui.py
```

Rating:

```powershell
python rating.py
```

## Weights

The embedded blob is a randomized placeholder. To use a real trained model,
replace the block between:

```text
R"B64(
...
)B64"
```

with your own `.srw` weights, or use:

```text
SakuraReversi.exe --embed-weights --weights your.srw \
  --source SakuraReversi.cpp --out SakuraReversi.cpp
```

No `.srw` weights are distributed in this repository.

## Weight format

`SRW1`:

```text
u32 magic = 0x31575253
u32 version = 1
u32 corner_count = 19683
u32 edge_count = 6561
u32 diag_count = 6561
u32 scalar_count = 10
f32 corner_scale
f32 edge_scale
f32 diag_scale
f32 scalar_scale
f32 bias
int8 corner[19683]
int8 edge[6561]
int8 diag[6561]
int8 scalar[10]
```

Total: 32,859 bytes.

## What is not included

- Trained weights
- Training data and self-play records
- Compiled binaries
- The private training loop

## License

MIT. See [LICENSE](LICENSE).
