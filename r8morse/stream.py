"""Streaming CPU inference for R8 Morse AI v1.0."""

import json
from pathlib import Path
import numpy as np
from scipy import signal
import onnxruntime as ort

MODEL = Path(__file__).resolve().parents[1] / "model"


def config(name):
    return json.loads((MODEL / name).read_text(encoding="utf-8"))


def session(name):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    return ort.InferenceSession(
        str(MODEL / name), sess_options=options, providers=["CPUExecutionProvider"]
    )


class Frontend:
    def __init__(self, config, af, rate):
        if not 250 < af < 3000 or rate not in (8000, 48000):
            raise ValueError("Unsupported AF/rate")
        self.af, self.rate = af, rate
        self.taps = np.asarray(config["fir48"], np.float64)
        self.sos = [np.asarray(v, np.float64) for v in config["sos"]]
        self.offsets = np.asarray(config["offsets_hz"])
        self.fir_state = np.zeros(240, np.float64)
        self.states = [np.zeros((len(s), 2, 11), np.complex128) for s in self.sos]
        self.previous = np.zeros((3, 11), np.complex128)
        self.floor = 0.03
        self.received = 0
        self.position = 0
        self.pending = np.empty(0, np.float32)
        self.closed = False

    def push(self, pcm, final=False):
        if self.closed:
            raise ValueError("Closed session")
        pcm = np.asarray(pcm, np.float32)
        if pcm.ndim != 1 or not np.isfinite(pcm).all():
            raise ValueError("Expected finite mono float32 PCM")
        x = pcm
        if self.rate == 48000 and len(x):
            x, self.fir_state = signal.lfilter(self.taps, [1.0], x, zi=self.fir_state)
            x = x[(-self.received) % 6 :: 6].astype(np.float32)
        self.received += len(pcm)
        x = np.concatenate((self.pending, x))
        if final:
            x = np.pad(x, (0, (-len(x)) % 80))
        count = len(x) // 80 * 80
        self.pending = x[count:].copy()
        x = x[:count]
        self.closed = final
        if not count:
            return np.empty((0, 99), np.float32)
        time = (self.position + np.arange(count)) / 8000
        z = x[:, None] * np.exp(-2j * np.pi * time[:, None] * (self.af + self.offsets))
        self.position += count
        branches = []
        for i, sos in enumerate(self.sos):
            v, self.states[i] = signal.sosfilt(sos, z, axis=0, zi=self.states[i])
            branches.append(v[79::80])
        values = np.stack(branches, axis=1)
        frames = []
        for v in values:
            a = np.abs(v)
            self.floor = (
                0.02 * max(0.003, float(np.median(a[2, [0, 1, 9, 10]])))
                + 0.98 * self.floor
            )
            cross = v * self.previous.conj()
            coherence = cross / (np.abs(cross) + 1e-6)
            confidence = a / (a + self.floor)
            frames.append(
                np.stack(
                    (
                        np.log1p(a / self.floor),
                        confidence * coherence.real,
                        confidence * coherence.imag,
                    ),
                    axis=-1,
                ).reshape(99)
            )
            self.previous = v
        return np.asarray(frames, np.float32)


class Decoder:
    """One continuous RX session at a fixed audio frequency."""

    def __init__(self, af, rate):
        settings = config("streaming.json")
        self.front = Frontend(config("frontend.json"), af, rate)
        self.vocab = config("vocabulary.json")["tokens"]
        self.project = session("feature-projection.onnx")
        self.encode = session("stateful-encoder.onnx")
        self.states = {
            n: np.full(
                v["shape"],
                v["initial"],
                np.int64 if v["dtype"] == "torch.int64" else np.float32,
            )
            for n, v in settings["state_inputs"].items()
        }
        self.buffer = np.zeros((1, 4, 128), np.float32)
        self.previous = 0
        self.frames = 0
        self.delta = settings["blank_delta"]
        self.rate = rate

    def push(self, pcm, final=False):
        f = self.front.push(pcm, final)
        if len(f):
            self.buffer = np.concatenate(
                (self.buffer, self.project.run(None, {"features": f[None]})[0]), axis=1
            )
        if final:
            self.buffer = np.pad(self.buffer, ((0, 0), (0, 8), (0, 0)))
        events = []
        heads = [[], [], []]
        # Bound per-call attention workspace even when a host submits a huge block.
        while len(self.buffer[0]) > 12:
            n = min(32, len(self.buffer[0]) - 12)
            result = self.encode.run(
                None, {"context": self.buffer[:, : n + 12], **self.states}
            )
            self.states = {f"state_{i}": s for i, s in enumerate(result[3:])}
            self.buffer = self.buffer[:, n:].copy()
            for parts, v in zip(heads, result[:3], strict=True):
                parts.append(v[0])
            logits = result[0][0].copy()
            logits[:, 0] += self.delta
            for token in logits.argmax(-1):
                self.frames += 1
                if token and token != self.previous:
                    events.append(
                        dict(
                            token=int(token),
                            time=self.frames * 0.01,
                            emitted=self.front.received / self.rate,
                        )
                    )
                self.previous = int(token)
        return (
            f,
            [
                (
                    np.concatenate(h)
                    if h
                    else np.empty([(0, 58), (0,), (0, 4)][i], np.float32)
                )
                for i, h in enumerate(heads)
            ],
            events,
        )
