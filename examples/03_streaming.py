"""Simulate a receiver feeding 20 ms of PCM at a time."""

import argparse
from _common import SAMPLE
from r8morse import MorseDecoder, read_wav

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("wav", nargs="?", default=SAMPLE)
parser.add_argument("--af", type=float, default=650)
args = parser.parse_args()

rate, audio = read_wav(args.wav)
step = rate // 50
blocks = (audio[i : i + step] for i in range(0, len(audio), step))
decoder = MorseDecoder(frequency=args.af)
print("Frame (s)   Available (s)   Symbol")
for symbol, frame, available in decoder.events(blocks, sample_rate=rate):
    print(f"{frame:9.3f}   {available:13.3f}   {symbol!r}", flush=True)
