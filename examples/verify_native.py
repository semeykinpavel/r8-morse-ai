"""Compare a compiled CLI to all bundled streaming transcripts."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from _common import ROOT

if len(sys.argv) < 2:
    raise SystemExit("Pass a native executable or java -cp ... MainKt as arguments")
cases = json.loads((ROOT / "tests/cases.json").read_text(encoding="utf-8"))
with tempfile.TemporaryDirectory() as work:
    path = Path(work) / "clip.f32"
    for name, case in cases.items():
        with np.load(ROOT / f"tests/{name}.npz") as arrays:
            arrays["pcm8"].astype("<f4").tofile(path)
        command = [
            *sys.argv[1:],
            str(ROOT / "model/model.onnx"),
            str(path),
            str(case["af_hz"]),
        ]
        result = subprocess.run(
            command, capture_output=True, text=True, errors="replace", timeout=60
        )
        if result.returncode:
            raise SystemExit(f"{name}: {result.returncode} {result.stderr}")
        actual = result.stdout.rstrip("\r\n")
        np.testing.assert_equal(actual, case["streaming_text"], err_msg=name)
        print(name, repr(actual), flush=True)
print(f"PASS: {len(cases)} native cases")
