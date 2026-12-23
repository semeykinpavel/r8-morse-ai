"""Export 8 kHz little-endian float32 PCM for the Kotlin and C++ examples."""

import argparse
from pathlib import Path
import numpy as np
from scipy.signal import lfilter
from _common import SAMPLE
from r8morse import read_wav
from r8morse.stream import config

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("wav", nargs="?", default=SAMPLE)
parser.add_argument("--out", default="clean.f32", type=Path)
args = parser.parse_args()
rate, x = read_wav(args.wav)
if rate not in (48000, 8000) or not 0 < len(x) <= 10 * rate or not np.isfinite(x).all():
    parser.error("Use up to 10 seconds of finite mono PCM at 8 or 48 kHz")
if rate == 48000:
    x = lfilter(config("frontend.json")["fir48"], [1.0], x)[::6]
with args.out.open("xb") as file:
    x.astype("<f4").tofile(file)
print(args.out, len(x), "samples at 8000 Hz")
