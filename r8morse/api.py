"""R8 Morse AI v1.0. CPU reference API."""

from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import lfilter
from scipy.special import log_softmax
from .stream import Decoder, Frontend, config, session
from .timing import prefix_beam, timing_words


def read_wav(path):
    rate, x = wavfile.read(Path(path))
    if x.dtype == np.int16:
        x = x.astype(np.float32) / 32768.0
    if x.dtype != np.float32 or x.ndim != 1:
        raise ValueError("Expected mono PCM16 or float32 WAV")
    return rate, x


def stream(blocks, af, rate):
    """Yield (symbol, frame time, available audio time) in seconds."""
    decoder = Decoder(af, rate)
    for block in blocks:
        _, _, events = decoder.push(block)
        for e in events:
            yield decoder.vocab[e["token"]], e["time"], e["emitted"]
    _, _, events = decoder.push([], final=True)
    for e in events:
        yield decoder.vocab[e["token"]], e["time"], e["emitted"]


def offline(pcm, af, rate):
    """Full graph + prefix beam + word timing. Short recordings only."""
    pcm = np.asarray(pcm, np.float32)
    cfg = config("frontend.json")
    front = Frontend(cfg, af, rate)
    if pcm.ndim != 1:
        raise ValueError("Expected mono PCM")
    if len(pcm) > rate * 30:
        raise ValueError(
            "Example limits dense attention to 30 s. Use stream() for long audio."
        )
    features = front.push(pcm, final=True)
    if not len(features):
        return ""
    logits = session("model.onnx").run(["logits"], {"features": features[None]})[0][0]
    policy = config("offline-decoder.json")
    logits[:, 0] += policy["blank_delta"]
    ids = prefix_beam(
        log_softmax(logits, axis=-1), width=policy["beam"], top=policy["top"]
    )
    tokens = config("vocabulary.json")["tokens"]
    text = "".join(tokens[i] for i in ids)
    if rate == 48000:
        pcm = lfilter(cfg["fir48"], [1.0], pcm)[::6].astype(np.float32)
    return timing_words(
        pcm, af, text, agreement=policy["agreement"], min_ratio=policy["min_ratio"]
    )


class MorseDecoder:
    """Decode a single audio pitch in Hz. No receiver tuning or WPM input."""

    def __init__(self, frequency=650):
        self.frequency = float(frequency)
        if not 250 < self.frequency < 3000:
            raise ValueError("Audio frequency must be strictly between 250 and 3000 Hz")

    def events(self, blocks, sample_rate=48000):
        """Yield (symbol, frame seconds, available seconds). Exhaust to flush."""
        return stream(blocks, af=self.frequency, rate=sample_rate)

    def decode_file(self, path, *, mode="stream"):
        """Read a mono PCM16 or float32 WAV. Offline mode is limited to 30 s."""
        if mode not in ("stream", "offline"):
            raise ValueError("Choose mode='stream' or mode='offline'")
        rate, samples = wavfile.read(Path(path), mmap=True)
        if rate not in (8000, 48000):
            raise ValueError("Use an 8000 or 48000 Hz WAV")
        if samples.ndim != 1 or samples.dtype not in (np.int16, np.float32):
            raise ValueError("Expected a mono PCM16 or float32 WAV")

        def convert(x):
            return x.astype(np.float32) / 32768.0 if x.dtype == np.int16 else x

        if mode == "offline":
            if len(samples) > rate * 30:
                raise ValueError("Use mode='stream' for recordings longer than 30 s")
            return offline(convert(samples), self.frequency, rate)
        step = rate // 5
        blocks = (convert(samples[i : i + step]) for i in range(0, len(samples), step))
        return "".join(symbol for symbol, _, _ in self.events(blocks, rate))
