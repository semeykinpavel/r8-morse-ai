# R8 Morse AI v1.0 · Model card

[Quick start](README.md) · [Architecture](docs/ARCHITECTURE.md) · [Integration](docs/INTEGRATION.md)

**Pavel Semeykin (R8QAU), [R8 Radio Software](https://r8qau.ru/)** · [Source](https://github.com/semeykinpavel/r8-morse-ai) · [Apache License 2.0](LICENSE) · [NOTICE](NOTICE)

## Intended use

Decode one selected continuous-wave Morse signal from demodulated receiver audio. Applications include a live text pane alongside a waterfall, review of recorded contacts, teaching and decoder research. Operators should confirm critical fields such as callsigns and reports by ear. A row of text alone does not establish that the selected station transmitted it.

The model does not search a band, demodulate IQ, separate all simultaneous transmitters, detect message boundaries, translate languages or verify callsigns. No speed input is required. There is no guaranteed speed range, minimum SNR or calibrated probability of correct reception.

## Identity and scope

| Item | Value |
|---|---|
| Model | R8 Morse AI v1.0 |
| Architecture | Frequency-conditioned local attention, four blocks, CTC + key + boundary heads |
| Exports | FP32 ONNX, opset 17, IR 8, batch 1. [Graph metadata and hashes](model/graphs.json) |
| Reference environment | Windows x64, Python 3.13, NumPy 2.1.3, SciPy 1.15.3, ONNX Runtime 1.23.2 CPU |
| Included | Three inference graphs, DSP constants, decoding policies, Python API, [examples for Python, Kotlin and C++](examples/README.md), synthetic fixtures and expected arrays |
| Integrity | [SHA-256 checksums](SHA256SUMS) for the public graphs, settings and examples |

## Offline results

On an independent test, the offline decoder recorded **5.96% character error rate (CER)** on ordinary signals. In the weak −12 dB group, **20 out of 600** messages matched exactly, including spaces. The speed comparison uses a separate, balanced set of recordings.

### Receiving weak signals

Each row covers a different mix of messages and interference. The 9 dB group did worse than the 0 dB group. Do not interpret these rows as a controlled sweep of one recording or as a receiver sensitivity curve.

| SNR | CER | Word error rate | Exact messages | Correct callsigns | Empty outputs |
|---:|---:|---:|---:|---:|---:|
| −18 dB | 99.62% | 100.00% | 0/144 | 0/101 | 132/144 |
| −15 dB | 97.38% | 100.00% | 0/144 | 0/84 | 89/144 |
| −12 dB | 84.85% | 97.61% | 20/600 | 10/388 | 249/600 |
| −9 dB | 62.07% | 86.55% | 24/144 | 16/90 | 43/144 |
| −6 dB | 58.27% | 79.27% | 35/144 | 19/88 | 50/144 |
| 0 dB | 42.59% | 56.82% | 60/144 | 38/91 | 46/144 |
| +9 dB | 61.06% | 72.41% | 43/144 | 25/86 | 51/144 |

Across all positive groups of the main test, the decoder recovered **302 of 1,156 callsign occurrences** exactly.

### Nearby stations at −12 dB

These three groups partition the same 600 weak messages above. With a close interferer the decoder returned no text for 205 of 389 transmissions.

| Interference | CER | Word error rate | Exact messages | Empty outputs |
|---|---:|---:|---:|---:|
| No interfering station | 69.00% | 93.40% | 8/86 | 10/86 |
| Close interfering station | 89.89% | 98.73% | 7/389 | 205/389 |
| Other interference | 80.75% | 97.13% | 5/125 | 34/125 |

### Speed and noise

A separate balanced test used 96 messages per speed group per condition. With clean audio, the decoder read **458 of 480 messages** exactly. With additive white Gaussian noise (AWGN) at −12 dB, that fell to **42 of 480**. Noise alone and a mixture of signals at the same nominal SNR are different tests.

![Exact messages out of 96 at five sending speeds](docs/figures/speed.png)

| Speed (WPM) | Clean CER | Clean exact | −12 dB AWGN CER | −12 dB AWGN exact |
|---|---:|---:|---:|---:|
| 5–10 | 1.15% | 91/96 | 25.81% | 29/96 |
| 10–20 | 4.01% | 87/96 | 51.50% | 12/96 |
| 20–30 | 0.69% | 93/96 | 67.65% | 1/96 |
| 30–40 | 0.17% | 95/96 | 78.16% | 0/96 |
| 40–46 | 0.78% | 92/96 | 85.42% | 0/96 |
| **Overall** | **1.28%** | **458/480** | **64.46%** | **42/480** |

Word error rates were 4.38% on clean audio and 93.52% with noise. There were 0 and 23 empty outputs respectively. The tested speed bins do not guarantee performance on an individual operator.

### False text without a target

In offline mode, 135 of 1,705 negative clips produced text. The interference-only clips below are a subset of those clips.

| Mode and material | Minutes | False characters/min | Upper 95% bound |
|---|---:|---:|---:|
| Offline, all negatives | 278.34 | 1.513 | 1.803 |
| Offline, interference only | 273.44 | 1.540 | 1.841 |

## How to read the numbers

CER counts substitutions, insertions and deletions relative to reference Morse tokens, excluding spaces. A prosign counts as one token. Exact match includes normalized spacing. Callsigns count repeated occurrences. False characters exclude spaces on audio with no target text. SNR values describe test recipes. They are not receiver meter readings. Results depend on timing, tuning, interference and the test mixture.

## Reproducibility and limits

`python verify.py` checks implementation parity on twelve synthetic fixtures, including incorrect predictions. It cannot reproduce the aggregate scores without the original evaluation corpora. The [case index](tests/cases.json) distinguishes the transmitted label from expected outputs. No independent test audio is distributed.

The model can drop leading characters at high speeds, merge repeated marks, omit spaces and emit plausible false callsigns. Compare [45 WPM](samples/fast45.wav), [repeats](samples/repeat.wav) and [weak audio](samples/weak.wav) against the reference. The empty result on [one interference-only fixture](samples/qrm_only.wav) does not establish a reliable silence detector.

The streaming graphs are the ones packaged with R8 SDR and the AI variant of R8 CW. This CPU reference does not certify performance on a particular phone, accelerator, quantized model or operating system. Measure end-to-end delay, memory and false output on the intended device.
