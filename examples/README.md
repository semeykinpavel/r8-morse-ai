# Seven ways to use R8 Morse AI

[Русский](README.ru.md) · [Home](../README.md) · [Integration details](../docs/INTEGRATION.md)

Run the commands from the **repository root** with Python 3.13 in a fresh virtual environment. For WAV files, streaming and the two audio demos, `python -m pip install -r requirements.txt` is enough. For live audio and plots install the extended set instead.

```sh
python -m pip install -r examples/requirements.txt
```

## 1. Decode a WAV

```sh
python examples/01_decode_wav.py
python examples/01_decode_wav.py samples/messages.wav --af 650 --offline
```

Expected lines are `CQ TEST` and `CQ DE R8QAU`. [Source](01_decode_wav.py).

```python
from r8morse import MorseDecoder

decoder = MorseDecoder(frequency=650)
print(decoder.decode_file("samples/clean.wav"))
print(decoder.decode_file("samples/messages.wav", mode="offline"))
```

Use a path to mono PCM16 or float32 WAV at 8 or 48 kHz. The default `mode="stream"` maps the audio file and processes 200 ms blocks. Each call starts fresh and returns a string. `mode="offline"` uses beam search and analyzes pauses for clips up to 30 seconds.

## 2. Listen through a microphone

```sh
python examples/02_microphone.py --demo
python examples/02_microphone.py --list
python examples/02_microphone.py --af 650 --seconds 15
```

[Microphone example](02_microphone.py) uses the system default recording input unless you supply `--device ID`. The last command opens the input for 15 seconds. The demo reads the bundled recording without opening a device. No audio is saved. Allow microphone access if your OS requires it. On Linux, install the PortAudio runtime if sounddevice cannot load it.

## 3. Process blocks as they arrive

```sh
python examples/03_streaming.py
```

[Streaming example](03_streaming.py) feeds 20 ms blocks. The first line after the header is `0.880   0.960   'C'`. Replace the generator with an iterator of mono float32 arrays from your own source. Input block sizes can vary. Consume the iterator to completion so the decoder flushes.

```python
from r8morse import MorseDecoder, read_wav

rate, audio = read_wav("samples/clean.wav")
blocks = (audio[i:i + 960] for i in range(0, len(audio), 960))
for symbol, frame_s, available_s in MorseDecoder(650).events(blocks, sample_rate=rate):
    print(f"{frame_s:.3f} {available_s:.3f} {symbol!r}")
```

![CW timing](../docs/figures/receive-en.png)

## 4. Select a receiver sound card

```sh
python examples/04_audio_device.py --demo
python examples/04_audio_device.py --list
python examples/04_audio_device.py --device 2 --channel 1 --rate 48000 --af 650 --seconds 30
```

Replace 2 with the input ID printed on **your** system. Channel numbers start at 1. Use demodulated receiver audio, not IQ. Select the pitch you hear in Hz. [Device example](04_audio_device.py) and [audio callback](_capture.py) pass blocks through a bounded queue. If input is lost, restart the session. A silent result can mean that no symbols were recognized. Try `--demo` first.

## 5. Display audio and decoded symbols

```sh
python examples/05_visualization.py --output cw-demo.png
python examples/05_visualization.py samples/callsign.wav --af 650
```

[Plot example](05_visualization.py) saves a PNG in the first command and opens a window in the second. Use short clips. Vertical markers show symbol availability in audio time. Shading starts at the corresponding frame. This interval excludes rendering and CPU time.

## 6. Android with Kotlin

The [Android guide](android/README.md) includes the Kotlin decoder, Android asset loading and a JVM command-line test. The app supplies 8 kHz mono samples. No Python runtime is needed on the phone.

## 7. Desktop C++

The [C++ guide](cpp/README.md) includes CMake instructions for a standalone C++17 application using ONNX Runtime.

Both native examples implement the 8 kHz frontend and run the full graph with greedy CTC. They accept **one clip up to 10 seconds** to bound memory. This is a compact example of inference, not a continuous receiver or the offline word-spacing policy. On `messages.wav` expect `CQDE R8QAU`. For continuous RX use the two stateful graphs described in the [porting guide](../docs/INTEGRATION.md).

## Check a port

```sh
python examples/test_api.py
python verify.py
```

The first command tests file handling, channel selection and simulated input loss. The second compares the implementation against 12 reference cases. [verify_native.py](verify_native.py) checks compiled programs against the same texts. [prepare_pcm.py](prepare_pcm.py) converts a short WAV into raw 8 kHz little-endian float32 PCM without a header. Choose a fresh `--out` path each time.
