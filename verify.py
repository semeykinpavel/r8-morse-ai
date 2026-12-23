"""Check the frozen outputs across packet sizes and decoder modes."""

from pathlib import Path
import hashlib, json
from itertools import cycle
import numpy as np
from r8morse import Decoder, offline, read_wav, stream

ROOT = Path(__file__).resolve().parent


def verify_case(name, case):
    rate, x = read_wav(ROOT / f"samples/{name}.wav")
    af = case["af_hz"]
    with np.load(ROOT / f"tests/{name}.npz") as ref:
        for sched in case["schedules"]:
            d = Decoder(af, rate)
            events = []
            arrays = [[], [], [], []]
            sizes = cycle(sched["block_samples"])
            pos = 0
            while True:
                final = pos >= len(x)
                n = next(sizes)
                features, heads, out = d.push(x[pos : pos + n], final=final)
                for arr, part in zip(arrays, [features, *heads], strict=True):
                    arr.append(part)
                events.extend(out)
                if final:
                    break
                pos += n
            for parts, key in zip(
                arrays, ["features", "logits", "key", "boundary"], strict=True
            ):
                atol, rtol = (2e-6, 2e-6) if key == "features" else (6e-5, 4e-5)
                np.testing.assert_allclose(
                    np.concatenate(parts),
                    ref[key],
                    atol=atol,
                    rtol=rtol,
                    err_msg=name + " " + key,
                )
            expected = [
                {k: v for k, v in e.items() if k != "frame"} for e in sched["events"]
            ]
            np.testing.assert_equal(events, expected)
            np.testing.assert_equal(
                "".join(d.vocab[e["token"]] for e in events), case["streaming_text"]
            )
        np.testing.assert_equal(
            "".join(s for s, _, _ in stream([ref["pcm8"]], af, 8000)),
            case["streaming_text"],
        )
        for audio, sr in [(x, rate), (ref["pcm8"], 8000)]:
            np.testing.assert_equal(offline(audio, af, sr), case["offline_text"])
    print(name, repr(case["streaming_text"]), repr(case["offline_text"]), flush=True)


if __name__ == "__main__":
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError("Checksum mismatch: " + name)
    cases = json.loads((ROOT / "tests/cases.json").read_text(encoding="utf-8"))
    for name, case in cases.items():
        verify_case(name, case)
    print(f"PASS: {len(cases)} cases")
