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
  <a href="#what-the-v2-run-taught-us"><b>Lessons</b></a> &nbsp;·&nbsp;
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
| Self-play with the FP8 net recorded as one CUDA graph a round | identical games | 1.5x moves a second | yes |
| Tensor-core attention, then Smolgen fused into it | same distance from FP32 | self-play 1.18x, then 445 to 510 moves a second | yes |
| `torch.compile` for training | same losses | 1.2x training steps | yes |
| Learning rate 3e-3 against 1e-2 | equal time, 200 games | +207 ± 53 | yes |
| Training-only "future" heads: the opponent's reply, and who controls each square 10 half-moves on | equal time, 400 games | +43 ± 30 | yes |
| Tree reuse: each search starts from the subtree under the last two moves | equal new positions, 400 games | +102 ± 29 | yes |
| Early exit after layer 2 | equal time, 200 games | +21 ± 41 | no |
| Blended minimax scores (N0 16 / 64), power mean, exact draw limits | equal positions, 400 games each | -12, +12, -29, -16 (± 27 to 29) | no |
| CPU tactical checker (C++, 12 half-moves in 0.2 s) | overrules on 1,500 real positions | changes 0.7% of moves; noticed only 15% of Kingsgrove's blunders | no |

### V2: from scratch, on its own games only

V2 is the same 384x8 net trained from zero on pure self-play and Syzygy, with every kept upgrade above. It is still training. Its progress against the 2560 net, in direct matches at 64 nodes a move:

| V2 generation | Training steps | Against the 2560 net | Elo |
|---|---|---|---|
| 41 | 15,200 | +5 =3 −192 | −590 ± 158 |
| 49 | 18,500 | +14 =3 −183 | −430 ± 94 |
| 61 | 22,800 | +28 =9 −163 | −285 ± 64 |
| 71 | 30,300 | +39 =7 −154 | −228 ± 58 |
| 95 | 38,500 | +76 =33 −291 | −209 ± 39 |

## What the V2 run taught us

- **Training on each position too often makes the net memorise results.** With each position trained on about 6 times, generations 4 and 5 lost to generation 3 (−47 and −26): the value head scored games it had seen far better than new ones. Down to 2 times, it recovered by generation 18.
- **Chained Elo flatters.** Each generation against the one before added up to about +100 from generation 71 to 95; a direct match against the 2560 net showed about +20. Progress is now judged by direct matches against a fixed opponent.
- **A learning-rate drop mid-run didn't help.** Dropping 3e-3 to 1e-3 at generation 45 gave +111 over the next 3,600 training steps, against +203 over the 4,000 before it. It went back to 3e-3; learning-rate schedules need their own controlled test.
- **More helper GPUs pay off; a deeper search on them didn't.** An RTX 4060 and a Google Colab L4 playing games over Tailscale (`sunder/v2/worker.py`) gave about 2.5x the self-play of one card. Making them search as deeply as the main PC gave no measurable gain: 0.011 Elo per training step against 0.017 with the lighter search, both within error.
- **Elo checks belong in their own process.** Pausing training for them cost about 40% of the run; a separate FP8 checker on every second generation costs about 10%.
- **Weakened Stockfish is a generous yardstick.** The 2560 comes from games against Stockfish's `UCI_Elo` levels, which make deliberate mistakes. On Lichess, against full-strength engine bots, the same net is rated about 2200.

## On Lichess

[KingsgroveBot](https://lichess.org/@/KingsgroveBot) plays rated games against other engine bots, rated from under 2000 to over 2800 (2261 in the middle). All 31 of its wins are against bots rated under 2400; in 31 games against bots rated 2400 or more it has 1 draw and 30 losses. It runs the 2560 net at about 5,000 to 20,000 positions a second, sharing the card with V2's training.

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
