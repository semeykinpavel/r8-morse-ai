import argparse
from . import read_wav, stream, offline


def main():
    parser = argparse.ArgumentParser(
        description="Transcribe a mono 8 or 48 kHz WAV with R8 Morse AI"
    )
    parser.add_argument("wav")
    parser.add_argument(
        "--af", type=float, required=True, help="Audio tone frequency in Hz"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--offline", action="store_true", help="Prefix beam + word timing (up to 30 s)"
    )
    mode.add_argument(
        "--events", action="store_true", help="Frame and availability times in seconds"
    )
    args = parser.parse_args()
    rate, x = read_wav(args.wav)
    if args.offline:
        print(offline(x, args.af, rate))
        return
    step = rate // 50
    blocks = (x[i : i + step] for i in range(0, len(x), step))
    for symbol, t, available in stream(blocks, args.af, rate):
        if args.events:
            print(f"{t:.3f} {available:.3f} {symbol!r}")
        else:
            print(symbol, end="", flush=True)
    if not args.events:
        print()


if __name__ == "__main__":
    main()
