"""Transcribe the example or supply your own mono WAV."""

import argparse
from _common import SAMPLE
from r8morse import MorseDecoder

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("wav", nargs="?", default=SAMPLE)
parser.add_argument("--af", type=float, default=650)
parser.add_argument("--offline", action="store_true")
args = parser.parse_args()

decoder = MorseDecoder(frequency=args.af)
print(decoder.decode_file(args.wav, mode="offline" if args.offline else "stream"))
