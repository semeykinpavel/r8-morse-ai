# R8 Morse AI v1.0

**R8 Morse AI decodes Morse code from receiver audio or a WAV file.** Tune in to a station and enter the pitch of its tone. The decoder displays text as the transmission arrives.

[Русский](README.ru.md) · [Examples](examples/README.md) · [Architecture](docs/ARCHITECTURE.md) · [Integration and API](docs/INTEGRATION.md) · [Model card](MODEL_CARD.md) · [Apache 2.0](LICENSE)

## Why use R8 Morse AI?

- **Adapts to sending speed.** The model follows the rhythm of dots, dashes and gaps. You can switch from slow practice code to a fast on-air exchange without entering a speed.
- **Reads clear signals accurately.** In a clean-audio test spanning 5 to 46 words per minute, the decoder read 458 of 480 messages without a single error, including spaces.
- **Decodes Morse in noise.** The decoder tracks the selected tone and compares it with signals at nearby frequencies. In heavy noise, slower transmissions were the easiest to copy.
- **Displays text as you receive it.** You can read a callsign while the station is still sending. If you have a recording, the decoder can take a second pass at word spacing.
- **Works offline.** The decoder processes audio locally on your device’s CPU. No GPU or cloud service is required.
- **Easy to integrate.** The two streaming model files total 3.60 MB. A Python API and examples for C++ and Android with Kotlin are available.

The same model runs in [R8 SDR](https://r8qau.ru/sdr/) and the AI edition of [R8 CW](https://r8qau.ru/cw/). [See how the model reads the callsign R8QAU](docs/ARCHITECTURE.md).

## Speed and noise

How does sending speed affect accuracy? In each of five speed ranges, the offline decoder processed 96 messages per condition. One set used clean audio and the other used additive white Gaussian noise (AWGN) at a signal-to-noise ratio of −12 dB.

**CER** is the character error rate. It counts substitutions, deletions and insertions relative to the reference length, excluding spaces. Lower is better. **Exact** counts messages that matched the entire reference, including spaces.

| Speed (WPM) | Clean CER | Clean exact | −12 dB AWGN CER | −12 dB AWGN exact |
|---|---:|---:|---:|---:|
| 5–10 | 1.15% | 91/96 | 25.81% | 29/96 |
| 10–20 | 4.01% | 87/96 | 51.50% | 12/96 |
| 20–30 | 0.69% | 93/96 | 67.65% | 1/96 |
| 30–40 | 0.17% | 95/96 | 78.16% | 0/96 |
| 40–46 | 0.78% | 92/96 | 85.42% | 0/96 |
| **Overall** | **1.28%** | **458/480** | **64.46%** | **42/480** |

On clean audio, the decoder copied 92 of 96 messages exactly even in the fastest group. In heavy noise, slower sending helped. At 5–10 WPM, 29 of 96 messages matched exactly. [Results for weak signals and interference from nearby stations](MODEL_CARD.md#receiving-weak-signals) are reported separately.

## First reception

Download the repository and open a terminal at its root. Use Python 3.13 for the examples.

1. Create a virtual environment with `python -m venv .venv`.
2. Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on Linux or macOS.
3. Install the dependencies and run the example.

```sh
python -m pip install -r requirements.txt
python -m r8morse samples/clean.wav --af 650
```

The [recording](samples/clean.wav) contains `CQ TEST` sent at 22 words per minute. The same text should appear in your terminal.

## Use it in your program

```python
from r8morse import MorseDecoder

decoder = MorseDecoder(frequency=650)
text = decoder.decode_file("samples/clean.wav")
print(text)  # CQ TEST
```

By default the decoder processes the WAV in blocks. To check word spacing on a recording up to 30 seconds, pass `mode="offline"`. Each file starts a fresh session.

[Seven runnable examples](examples/README.md) cover WAV files, microphone input, streaming, a receiver sound card, visualization, [Android with Kotlin](examples/android/README.md) and [C++](examples/cpp/README.md).

![From a 650 Hz tone to CQ TEST](docs/figures/receive-en.png)

### Watch the first letter arrive

```sh
python -m r8morse samples/clean.wav --af 650 --events
```

The first line is `0.880 0.960 'C'`. The decoder assigns **C** to the frame ending at 0.880 s. It can emit the letter once it has received 0.960 s of audio. The next letter, **Q**, appears at 1.840 s. A space follows at 2.100 s. The last **T** arrives at 3.360 s. The upper trace shows the marks in the audio. The lower trace shows when each character becomes available.

**Try your own file.** Place `my-call.wav` next to the README. If the tone is 700 Hz, run `python -m r8morse my-call.wav --af 700`.

**Which frequency should I use?** If the radio is tuned to 7.030 MHz and the tone in your headphones is 700 Hz, use `--af 700`. Supply a mono PCM16 or float32 WAV at 8 or 48 kHz. For SDR, select and demodulate one channel first. The model accepts audio rather than raw IQ. The CLI loads the file into memory and simulates 20 ms blocks by default.

## Compare decoding modes

| Recording | Sent | Streaming | Offline |
|---|---|---|---|
| [Callsign](samples/callsign.wav) | `R8QAU` | `R8QAU` | `R8QAU` |
| [Two transmissions](samples/messages.wav) | `CQ` then `DE R8QAU` | `CQDE R8QAU` | `CQ DE R8QAU` |
| [45 WPM](samples/fast45.wav) | `TEST 599` | `EST 599` | `EST 599` |
| [−12 dB](samples/weak.wav) | `CQ TEST` | `QTE4` | `QTE4` |

```sh
python -m r8morse samples/messages.wav --af 650
python -m r8morse samples/messages.wav --af 650 --offline
python -m r8morse samples/callsign.wav --af 650 --events
```

For `messages.wav` the streaming decoder prints `CQDE R8QAU`. Whole-clip decoding aligns pauses with characters and restores the space in `CQ DE R8QAU`. With `--events` you see the frame time, the amount of audio received in seconds and the character.

## Stream audio in Python

```python
from r8morse import read_wav, stream, offline

rate, audio = read_wav("samples/callsign.wav")
blocks = (audio[i:i + 960] for i in range(0, len(audio), 960))
for symbol, t, available in stream(blocks, af=650, rate=rate):
    print(symbol, end="", flush=True)
print()
print(offline(audio, af=650, rate=rate))
```

Both lines read `R8QAU`. For live audio, replace the block generator with a stream of mono float32 arrays from your receiver. Use one decoder instance per station. When retuning, finish the current stream and start a new one. The [integration guide](docs/INTEGRATION.md) covers block handling and finalization. Run `python verify.py` to check the hashes and 12 reference cases.

## Capabilities and limitations

The model outputs A–Z, digits, spaces, selected punctuation and prosigns including `<AR>` and `<SK>`. It also scores key state and mark and character boundaries. The [58 classes](model/vocabulary.json) include the CTC blank. The vocabulary has no Cyrillic letters. The model adapts to the sending rhythm without reporting a WPM value. It does not scan for stations, check callsigns against a directory or detect message endings.

During pauses, the decoder may pick up a neighboring station. Confirm the callsign by ear before logging the contact. [Test conditions and examples of errors](MODEL_CARD.md).

[Report a reproducible problem](docs/INTEGRATION.md#reporting-a-problem)

## License

The code, model weights, documentation and examples are licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for project attribution.
