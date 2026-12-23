"""A bounded audio callback queue. Never splice across missing samples."""

import argparse
import queue
from threading import Event

from _common import SAMPLE
from r8morse import MorseDecoder, read_wav


def capture(sd, args):
    blocks = queue.Queue(maxsize=100)
    failed = Event()
    channel = args.channel - 1
    step = args.rate // 50

    def callback(data, frames, timing, status):
        if status:
            failed.set()
            return
        try:
            blocks.put_nowait(data[:, channel].copy())
        except queue.Full:
            failed.set()

    with sd.InputStream(
        device=args.device,
        samplerate=args.rate,
        channels=args.channel,
        dtype="float32",
        blocksize=step,
        callback=callback,
    ) as source:
        remaining = max(1, round(args.rate * args.seconds))
        while remaining:
            if failed.is_set() or not source.active:
                raise RuntimeError("Audio discontinuity. Restart reception.")
            try:
                block = blocks.get(timeout=3)
            except queue.Empty as err:
                raise RuntimeError(
                    "Audio input timed out. Check the selected device."
                ) from err
            yield block[:remaining]
            remaining -= min(remaining, len(block))


def main(device_required=False):
    parser = argparse.ArgumentParser(description="Live mono CW reception")
    parser.add_argument("--af", type=float, default=650, help="Audio pitch in Hz")
    parser.add_argument("--rate", type=int, choices=[8000, 48000], default=48000)
    parser.add_argument(
        "--channel", type=int, default=1, help="Input channel (1-based)"
    )
    parser.add_argument("--device", type=int, help="Input device ID")
    parser.add_argument("--seconds", type=float, default=15)
    parser.add_argument(
        "--list", action="store_true", help="List audio inputs and exit"
    )
    parser.add_argument(
        "--demo", action="store_true", help="Replay clean.wav, no device"
    )
    args = parser.parse_args()
    if args.channel < 1 or not 0 < args.seconds < float("inf"):
        parser.error("Use positive channel and finite positive duration")
    decoder = MorseDecoder(frequency=args.af)
    if args.demo:
        rate, x = read_wav(SAMPLE)
        step = rate // 50
        blocks = (x[i : i + step] for i in range(0, len(x), step))
    else:
        try:
            import sounddevice as sd
        except (ImportError, OSError):
            parser.error("Install sounddevice and the PortAudio system library")
        if args.list:
            for i, d in enumerate(sd.query_devices()):
                if d["max_input_channels"]:
                    print(i, d["name"], "-", d["max_input_channels"], "input(s)")
            return
        if device_required and args.device is None:
            parser.error("Use --list, then supply --device ID")
        sd.check_input_settings(
            device=args.device,
            channels=args.channel,
            samplerate=args.rate,
            dtype="float32",
        )
        rate = args.rate
        blocks = capture(sd, args)
    try:
        for symbol, _, _ in decoder.events(blocks, rate):
            print(symbol, end="", flush=True)
    finally:
        blocks.close()
        print()
