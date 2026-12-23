"""Run from the checkout with python examples/test_api.py."""

from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
import numpy as np
from scipy.io import wavfile

from _common import SAMPLE
from _capture import capture
from r8morse import MorseDecoder, read_wav


class TestExamples(unittest.TestCase):
    def test_api(self):
        decoder = MorseDecoder(frequency=650)
        self.assertEqual(decoder.decode_file(SAMPLE), "CQ TEST")
        messages = SAMPLE.with_name("messages.wav")
        self.assertEqual(decoder.decode_file(messages), "CQDE R8QAU")
        self.assertEqual(decoder.decode_file(messages, mode="offline"), "CQ DE R8QAU")
        self.assertEqual(list(decoder.events([], 8000)), [])

    def test_input(self):
        for af in (250, 3000, float("nan")):
            with self.assertRaises(ValueError):
                MorseDecoder(af)
        decoder = MorseDecoder()
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "test.wav"
            rate, x = read_wav(SAMPLE)
            wavfile.write(wav, rate, (x * 32768).astype(np.int16))
            self.assertEqual(decoder.decode_file(wav), "CQ TEST")
            for sr, audio in [
                (44100, x),
                (rate, x[:, None].repeat(2, axis=1)),
                (8000, np.full(80, np.nan, np.float32)),
            ]:
                wavfile.write(wav, sr, audio)
                with self.assertRaises(ValueError):
                    decoder.decode_file(wav)
            wavfile.write(wav, 8000, np.zeros(31 * 8000, np.int16))
            with self.assertRaises(ValueError):
                decoder.decode_file(wav, mode="offline")
            self.assertEqual(decoder.decode_file(wav), "")

    def test_callback_and_channel(self):
        rate, x = read_wav(SAMPLE)
        args = SimpleNamespace(rate=rate, channel=2, seconds=15, device=1)

        class Input:
            active = True

            def __init__(self, callback, **kwargs):
                self.callback = callback

            def __enter__(self):
                self.callback(np.column_stack((x * 0, x)), len(x), None, False)
                return self

            def __exit__(self, *exc):
                self.active = False

        gen = capture(SimpleNamespace(InputStream=Input), args)
        try:
            self.assertEqual(
                "".join(e[0] for e in MorseDecoder().events([next(gen)], rate)),
                "CQ TEST",
            )
        finally:
            gen.close()

        class Overflow(Input):
            def __enter__(self):
                self.callback(None, 0, None, True)
                return self

        with self.assertRaises(RuntimeError):
            next(capture(SimpleNamespace(InputStream=Overflow), args))


if __name__ == "__main__":
    unittest.main()
