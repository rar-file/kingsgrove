"""Net against net with a different search budget each.   python sunder/v2/duel.py A.pt nodesA B.pt nodesB games"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
from gentle import calm
calm()
from arena import NetPlayer, elo, match
from net import load
if __name__ == "__main__":
    a, na, b, nb, games = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
    t = match(NetPlayer(load(a)[0], games // 2, na), NetPlayer(load(b)[0], games // 2, nb), games, seed=77)
    print(f"{os.path.basename(a)} at {na} nodes vs {os.path.basename(b)} at {nb}: +{t[0]} ={t[1]} -{t[2]}, Elo {elo(t)[0]:+.0f} +/- {elo(t)[1]:.0f}", flush=True)
