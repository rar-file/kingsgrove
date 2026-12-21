<p align="center">
  <img src="docs/banner_demo.svg" alt="Kingsgrove drawn as a Windows 95 desktop. A Kingsgrove.exe window replays a full demo game on a chessboard (Stockfish 16 playing both sides, drawn by the 50-move rule) while its engine panel shows each move and eval, 20,000 positions a second, 384x8 net in FP8, rating 2560 on Stockfish's UCI_Elo scale (not an official rating). A Welcome window: a chess engine that teaches itself on one gaming GPU; 0 human games and 0 Stockfish labels; every idea must win a match to stay; climbing to 4000, now at 2560." width="100%">
</p>

<p align="center">
  <img alt="rating 2560" src="https://img.shields.io/badge/rating-2560-000080?style=flat">
  <a href="https://lichess.org/@/KingsgroveBot"><img alt="Lichess blitz 2204" src="https://img.shields.io/badge/lichess_blitz-2204-000080?style=flat"></a>
  <img alt="one RTX 5060 Ti" src="https://img.shields.io/badge/GPU-one_RTX_5060_Ti-008080?style=flat">
  <img alt="python 3.14" src="https://img.shields.io/badge/python-3.14-808080?style=flat">
  <img alt="Stockfish labels: 0" src="https://img.shields.io/badge/stockfish_labels-0-000080?style=flat">
  <img alt="human games: 0" src="https://img.shields.io/badge/human_games-0-000080?style=flat">
</p>

<p align="center">
  <a href="#how-it-works"><b>How it works</b></a> &nbsp;·&nbsp;
  <a href="#results-so-far"><b>Results</b></a> &nbsp;·&nbsp;
  <a href="#on-lichess"><b>Lichess</b></a> &nbsp;·&nbsp;
  <a href="#what-didnt-work"><b>Recycle Bin</b></a> &nbsp;·&nbsp;
  <a href="#play-it"><b>Play it</b></a> &nbsp;·&nbsp;
  <a href="#running-it"><b>Running it</b></a>
</p>

# Kingsgrove

**A self-taught chess engine on one gaming GPU, where every idea has to win a match to stay.**

Kingsgrove does nearly all of its work on the graphics card: the rules, the search and the net. It learns only from its own games and the Syzygy endgame tables. Stockfish is used to measure strength, never to train. A grove because it grows thousands of search trees side by side; the king because that's what every game is about.

The code still lives in `sunder/`, the engine's working name.

Built and tested on an RTX 5060 Ti 16 GB with a Ryzen 7 5800X, on Windows 11, with PyTorch 2.16 + CUDA 13.2. No CUDA toolkit or Visual Studio is needed: the CUDA kernels are compiled at start-up by PyTorch's own runtime compiler.

## How it works

<p align="center">
  <img src="docs/how.svg" alt="How it works, as Windows 95 windows. CPU: queues one replay a round, then reads the answer once. GPU, one round recorded as CUDA graphs, in thousands of trees: choose the best new lines, ask the net, back up scores, price untried moves, next round. Learning: self-play, endgame tables, training, new net, and round again. A Stockfish dialog: it only measures strength and never trains Kingsgrove." width="100%">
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
  <img src="docs/results.svg" alt="A Results window: rating on Stockfish's UCI_Elo scale, V1 2117 (95% range 2051 to 2186) and V2 2560 (95% range 2495 to 2629), on one axis from 2000 to 2700. Not official ratings." width="100%">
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
| CPU tactical checker (C++, 12 half-moves in 0.2 s) | overrules on 1,500 real positions | changes 0.7% of moves; noticed only 15% of Kingsgrove's blunders | no |

V2 proper, the 384x8 net trained from scratch on pure self-play, is training now. At generation 95, after 38,500 training steps, it was still 209 ± 39 Elo behind the 2560 net in a direct 400-game match. It had been 590 behind at generation 41.

## On Lichess

[KingsgroveBot](https://lichess.org/@/KingsgroveBot) plays rated games against other engine bots, most of them rated 2300 to 3000. It runs the 2560 net at about 5,000 to 20,000 positions a second, sharing the card with V2's training.

| Games | Won | Drawn | Lost | Blitz | Rapid |
|---|---|---|---|---|---|
| 82 | 31 | 9 | 42 | 2204 | 2169 |

Its first 11 games were all losses to bots rated 2320 to 2980; it won 31 of the next 71. Bot ratings on Lichess come from bot-against-bot games, so they don't line up with human ratings or with the `UCI_Elo` scale above.

## What didn't work

<p align="center">
  <img src="docs/bin.svg" alt="The Recycle Bin: early exit after layer 2 +21 ± 41; blended minimax backup N0 16 −12 ± 29 and N0 64 +12 ± 27; power-mean backup −29 ± 28; exact draw limits −16 ± 29; CPU tactical checker noticed only 15% of the blunders; volatility-scaled heat 0.5 −12 ± 30 and 1.0 −46 ± 29; training in FP8, the loss went NaN; Muon optimizer instead of AdamW −676 ± 127; exact attack and pin inputs, no gain on the exam; value target blending the result with the score 6 plies on −10 ± 29; per-move Q head, even as a perfect guess, +28 ± 30; value head reading every square, 12 attention heads of 32 and a 256-wide Smolgen summary, no better on the exam; stopping the search once the move is settled saved only 4.7% of the work." width="100%">
</p>

Ideas that didn't prove themselves go in the bin, with their numbers. Some may be restored after retests.

## Play it

```
python sunder/play.py                    # then open http://localhost:8095
```

A Windows 95 desktop in the browser where `Kingsgrove.exe` is a board you play against: pick a colour and a thinking time, then drag or click your moves. The Engine window shows Kingsgrove's eval, win/draw/loss, positions a second and its main line; Moves.txt keeps the game. The page is one file, `sunder/web/play95.html`, with no outside requests. It needs the GPU and the 384x8 net (`--net`, by default `runs/v2_probe/384x8.pt`); trained weights are gitignored, so they aren't in this repository.

## Running it

Needs Python 3.14, PyTorch with CUDA, `python-chess`, and `ziglang` for the CPU checker. Not in this repository: the Syzygy tables (`syzygy/`), Stockfish (`stockfish/`), trained nets and games (`runs/`), and `sunder/v2/sample.pt` (4,096 positions used to set the FP8 scales; `fast_test.py`'s `data()` makes it from a run's `positions.pt`). The rule tests compare against the original `gpu_chess.py`, kept one folder above this one.

```
python sunder/test_rules.py              # rules against perft and python-chess
python sunder/test_search.py             # the search
python sunder/train.py --hours 8         # self-play training
python sunder/uci.py --net runs/main/gen_0023.pt
python sunder/gauntlet.py --net <net.pt> --levels 2100 2400 2700
```
