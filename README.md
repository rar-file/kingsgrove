<p align="center">
  <img src="docs/banner.svg" alt="kingsgrove: a chessboard with the layers of a neural net stacked above it as glass planes; on each layer the squares it attends to rise as blocks spreading out from the king, and one green line runs up through every layer to the best move." width="100%">
</p>

<p align="center">
  <img alt="rating 2560" src="https://img.shields.io/badge/rating-2560-2E6B30?style=flat-square">
  <img alt="one RTX 5060 Ti" src="https://img.shields.io/badge/GPU-one_RTX_5060_Ti-2E6B30?style=flat-square">
  <img alt="python 3.14" src="https://img.shields.io/badge/python-3.14-0A0A0A?style=flat-square">
  <img alt="Stockfish labels: 0" src="https://img.shields.io/badge/stockfish_labels-0-0A0A0A?style=flat-square">
</p>

<p align="center">
  <a href="#how-it-works"><b>How it works</b></a> &nbsp;·&nbsp;
  <a href="#results-so-far"><b>Results</b></a> &nbsp;·&nbsp;
  <a href="#running-it"><b>Running it</b></a>
</p>

# Kingsgrove

**A self-taught chess engine on one gaming GPU, where every idea has to win a match to stay.**

Kingsgrove does nearly all of its work on the graphics card: the rules, the search and the net. It learns only from its own games and the Syzygy endgame tables. Stockfish is used to measure strength, never to train. A grove because it grows thousands of search trees side by side; the king because that's what every game is about.

The code still lives in `sunder/`, the engine's working name.

Built and tested on an RTX 5060 Ti 16 GB with a Ryzen 7 5800X, on Windows 11, with PyTorch 2.16 + CUDA 13.2. No CUDA toolkit or Visual Studio is needed: the CUDA kernels are compiled at start-up by PyTorch's own runtime compiler.

## How it works

<p align="center">
  <img src="docs/how.svg" alt="The CPU queues one replay a round; the GPU chooses lines, asks the net, passes scores up and prices every line; self-play, endgame tables and training make a new net; Stockfish only measures strength." width="100%">
</p>

- **Rules on the GPU** (`sunder/kernels.py`): bitboard move generation and Zobrist hashing in CUDA C++. They match the published perft counts and python-chess move for move.
- **Search on the GPU** (`sunder/search.py`): many trees side by side with no waiting on the CPU inside a round. One tree for a match game, thousands for self-play. Proven wins and losses are tracked exactly.
- **Net** (`sunder/net.py`): a transformer over the 64 squares, with position-dependent attention (Smolgen). It predicts win/draw/loss, a policy over moves, and how many moves are left.
- **Self-play** (`sunder/selfplay.py`): thousands of games at once with Gumbel root search. Positions with 5 men or fewer are settled by Syzygy.
- **Training** (`sunder/train.py`) and Elo checks against earlier generations and Stockfish at set levels (`sunder/arena.py`, `sunder/gauntlet.py`).
- **Playing** (`sunder/uci.py`): a UCI engine for chess apps. Nets 256 wide or more run in FP8 with the whole net and the search steps recorded as CUDA graphs (`sunder/v2/fast.py`, `sunder/v2/whole.py`).

`sunder/v2/` holds the V2 experiments, each kept only if it wins a real match or is a speed-up with identical answers.

## Results so far

<p align="center">
  <img src="docs/results.svg" alt="Rating on Stockfish's UCI_Elo scale: V1 2117 (95% range 2051 to 2186); V2 2560 (95% range 2495 to 2629)." width="100%">
</p>

Ratings are on Stockfish's own `UCI_Elo` scale, from real-time games at 0.25 s a move with 30 known openings played with both colours. They are not official ratings.

| Engine | Rating | 95% range |
|---|---|---|
| V1, 128x4 net after 8 hours of self-play | 2117 | 2051 to 2186 |
| 384x8 net, 1 hour of training on V1's own games, FP8 | **2560** | 2495 to 2629 |

| V2 change | Test | Result | Kept |
|---|---|---|---|
| 384x8 net against V1 | equal time, 200 games | +153 ± 48 | yes |
| FP8 + CUDA graphs against FP16 + CUDA graphs | equal time, 200 games | +158 ± 45 | yes |
| Search steps recorded as CUDA graphs | identical answers | +9% positions a second | yes |
| Early exit after layer 2 | equal time, 200 games | +21 ± 41 | no |
| Blended minimax scores (N0 16 / 64), power mean, exact draw limits | equal positions, 400 games each | -12, +12, -29, -16 (± 27 to 29) | no |
| CPU tactical checker (C++, 12 half-moves in 0.2 s) | overrules on 1,500 real positions | changes 0.7% of moves, no clear gain | not yet |

## Running it

Needs Python 3.14, PyTorch with CUDA, `python-chess`, and `ziglang` for the CPU checker. Not in this repository: the Syzygy tables (`syzygy/`), Stockfish (`stockfish/`), trained nets and games (`runs/`), and `sunder/v2/sample.pt` (4,096 positions used to set the FP8 scales; `fast_test.py`'s `data()` makes it from a run's `positions.pt`). The rule tests compare against the original `gpu_chess.py`, kept one folder above this one.

```
python sunder/test_rules.py              # rules against perft and python-chess
python sunder/test_search.py             # the search
python sunder/train.py --hours 8         # self-play training
python sunder/uci.py --net runs/main/gen_0023.pt
python sunder/gauntlet.py --net <net.pt> --levels 2100 2400 2700
```
