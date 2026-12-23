# Integration guide

[Quick start](../README.md) · [Signal math](ARCHITECTURE.md) · [Model card](../MODEL_CARD.md)

## Start with the small API

```python
from r8morse import MorseDecoder

decoder = MorseDecoder(frequency=650)
print(decoder.decode_file("samples/clean.wav"))  # CQ TEST
print(decoder.decode_file("samples/messages.wav", mode="offline"))  # CQ DE R8QAU
```

Use `decoder.events(blocks, sample_rate=48000)` to iterate over symbol, frame time and availability time. Each call creates an independent session. Supply one iterator per reception, not a fresh call for each packet. The [examples](../examples/README.md) include microphone and sound card input, a plot, and short-clip ports for Kotlin and C++.

## Choose a path

| Use case | Entry point | Files |
|---|---|---|
| Receiver or long recording | `stream(blocks, af, rate)` or `Decoder.push` | [Projection](../model/feature-projection.onnx), [encoder](../model/stateful-encoder.onnx) |
| Short recording | `offline(pcm, af, rate)` | [Full graph](../model/model.onnx), [offline policy](../model/offline-decoder.json) |

Keep the model folder beside `r8morse`. Both paths use [frontend coefficients](../model/frontend.json) and the [vocabulary](../model/vocabulary.json). Streaming also reads [state definitions](../model/streaming.json). All inference runs on CPU. The standalone Python directory can be imported from the repository root. There is no pip package to fetch by model name.

## Audio contract

Use finite, single-channel float32 samples at exactly 8,000 or 48,000 Hz. Divide signed PCM16 by 32768. For PCM24, sign-extend and divide by 8388608. Never pass interleaved stereo as mono. Choose a channel or use the mean for a compatible mix. Preserve amplitude across blocks and avoid per-clip normalization. Input may be any block length.

Use a fixed pitch strictly between 250 and 3000 Hz. For a first test, use the bundled 650 Hz example. A waterfall cursor can supply the audio offset after demodulation. Give each independent tone its own decoder and budget CPU accordingly.

## A receiver worker in Python

Run inference on a worker that consumes a queue of audio blocks. Keep the audio callback short. The following example replays a WAV in 20 ms blocks and prints the two clocks.

```python
from r8morse import Decoder, read_wav

rate, audio = read_wav("samples/clean.wav")
rx = Decoder(af=650, rate=rate)

def accept(pcm, final=False):
    features, (logits, key, boundary), events = rx.push(pcm, final=final)
    for event in events:
        symbol = rx.vocab[event["token"]]
        print(f"{event['time']:.3f} {event['emitted']:.3f} {symbol!r}")

step = rate // 50
for start in range(0, len(audio), step):
    accept(audio[start:start + step])
accept([], final=True)
```

The first line should be `0.880 0.960 'C'`. Frame time is the one-based output frame number × 0.01 s. Availability is total input samples received divided by source rate. Block size can shift availability. Neither clock measures CPU time. In each call features can lead the output heads by up to the pending lookahead. On flush, heads may arrive without new features. Concatenate each sequence independently.

Preserve state through silence, ordinary USB boundaries, interference and speed changes. On retune, source change, RX/TX transition or lost samples, end the old stream once, attribute its final events to that stream and start a fresh decoder. Flag missing audio. Calling `push` on a closed stream raises an error. On invalid input or inference failure display the failure and allow manual or DSP reception.

## Porting the graphs

Use float32, row-major, batch one except for the integer counters. Graph names, order and symbolic dimensions are available in [graphs.json](../model/graphs.json).

| Graph | Inputs | Outputs |
|---|---|---|
| `model.onnx` | `features [1,T,99]` | `logits [1,T,58]`, `key [1,T]`, `boundary [1,T,4]` |
| `feature-projection.onnx` | `features [1,F,99]` | `projected [1,F,128]` |
| `stateful-encoder.onnx` | `context [1,N+12,128]` and 12 states | Same three heads for N frames and `next_state_0` through `next_state_11` |

Skip graph calls for zero frames. For layer L in 0…3 initialize these states.

| Suffix of `state_` | Type and shape | Initial value | Contents |
|---|---|---|---|
| 3L | float32 [1,128,128] | 0 | attention history |
| 3L+1 | float32 [1,128,4] | 0 | temporal convolution history |
| 3L+2 | int64 [1] | 128 | unfilled leading history |

Total state tensor storage is 270,368 bytes, excluding the projected buffer and runtime workspace. Keep all states, including the integer counters. Preserve oscillator phase, decimation phase, FIR and IIR states, noise floor, previous complex values, residual PCM and previous CTC class.

```text
start with four zero projected frames and previous ID 0
for each input block, including one final call:
    resample and form complete 80-sample frames
    on final only, zero-pad a partial frame if present (no FIR tail)
    project new features and append them to the buffer
    on final only, append eight zero projected vectors
    while buffer length > 12:
        N = min(32, length - 12)
        run encoder on first N+12 vectors and all states
        retain each next_state_i as state_i
        discard exactly N vectors from the front
        decode N frames with the streaming CTC rule
```

See [CTC details](ARCHITECTURE.md) and [stream.py](../r8morse/stream.py). Running the full graph on successive isolated windows loses context and can duplicate letters. Its dense attention workspace grows quadratically with sequence length. The 30 s example guard is a host limit, not a memory guarantee.

## Android and native ports

Start with ONNX Runtime CPU and the same FP32 graphs. For an Android Kotlin project the reference dependency is `implementation("com.microsoft.onnxruntime:onnxruntime-android:1.23.2")`. Keep sessions open, copy next states before closing native result objects, and use double precision for the DSP operations. Compare a port in stages before changing the execution provider.

1. Check SHA-256 against [SHA256SUMS](../SHA256SUMS). Feed the features from [clean.npz](../tests/clean.npz) directly to the graph.
2. Compare PCM → features separately. Check offsets, mixer sign, SOS state, noise-floor update order and flatten order if drift starts early.
3. Replay [all schedules](../tests/cases.json). Match tokens, frame times and text exactly. For features allow absolute and relative tolerances 2e−6. For raw logits, key and boundary use absolute 6e−5 and relative 4e−5. Test final partial frames and repeated symbols.
4. On the target device measure total latency, audio queue growth and memory over a sustained session. Exercise disconnect, retune and reconnect. Verify that audio remains available when the decoder is disabled.

## Reporting a problem

Include the model version, runtime, device, input rate, selected AF, mode, block sizes, observed result and expected result. Identify a bundled fixture if possible. Share recordings only if you have permission to publish them.
