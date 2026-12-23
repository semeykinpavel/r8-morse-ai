"""Plot the waveform and the actual arrival times of decoded symbols."""

import argparse
from _common import SAMPLE
from r8morse import MorseDecoder, read_wav

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("wav", nargs="?", default=SAMPLE)
parser.add_argument("--af", type=float, default=650)
parser.add_argument("--output", help="Save a PNG instead of opening a window")
args = parser.parse_args()
import matplotlib

if args.output:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

rate, audio = read_wav(args.wav)
if not len(audio):
    parser.error("Empty WAV")
step = rate // 50
blocks = (audio[i : i + step] for i in range(0, len(audio), step))
events = list(MorseDecoder(args.af).events(blocks, rate))
text = "".join(s for s, _, _ in events)
print(text)
fig, ax = plt.subplots(figsize=(12, 4), layout="constrained")
ax.set_facecolor("#0b2032")
ax.plot(np.arange(len(audio)) / rate, audio, lw=0.55, color="#65e4c2")
for symbol, frame, available in events:
    ax.axvspan(frame, available, color="#92bbff", alpha=0.18)
    ax.axvline(available, lw=1, color="#ffd18b")
    ax.text(
        available,
        0.93,
        symbol if symbol != " " else "space",
        transform=ax.get_xaxis_transform(),
        ha="center",
        color="#ffd18b",
        weight="bold",
    )
ax.set(
    xlabel="Audio time (s)   /   shaded: frame to availability",
    ylabel="PCM",
    title=f"R8 Morse AI   /   {args.af:g} Hz   /   {text}",
)
ax.margins(x=0.04, y=0.28)
if args.output:
    fig.savefig(args.output, dpi=160)
else:
    plt.show()
