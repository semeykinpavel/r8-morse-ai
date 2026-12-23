# R8 Morse AI architecture

[Home](../README.md) · [Русский](ARCHITECTURE.ru.md) · [Integration](INTEGRATION.md) · [Metrics](../MODEL_CARD.md)

[Listen to the callsign R8QAU](../samples/callsign.wav). The first three marks are **dot, dash, dot**. That spells **R**. How does the decoder know the letter ends there? A fourth dot after a short gap would make it **L**.

The gap matters. To tell the two characters apart, the model uses the rhythm of earlier marks and a short stretch of audio ahead. Let’s follow the first letter from sound to text.

![Three marks at the start of the clip, the filter bank, the neural network and the CTC decoder](figures/signal-en.png)

[View SVG](figures/signal-en.svg)

There are three stages. Filters measure the signal around the selected frequency. The network scores possible characters. A decoder turns those scores into a string. **The ONNX files contain just the network.** Filtering and text decoding run separately.

## 1. What the network receives

The pitch in this clip is **650 Hz**, the tone you hear in your headphones. When you select a different pitch, the filter bank moves with it. The network receives the measurements from those filters, so it needs no separate `650` input.

The decoder measures 11 frequencies centered on the selected tone. Three filters process each frequency. A narrow filter separates nearby tones more selectively, while a wider one follows key presses and releases more quickly. This gives **33 channels**. A strong neighboring station can still interfere.

![The first 700 ms in three filter groups, highlighting the center channel at frame 39](figures/filters-en.png)

[View SVG](figures/filters-en.svg)

Each row is one channel. Darker shades indicate a stronger signal relative to the background. The dash spans fewer rows in the top group, while its edges are sharper in the bottom group.

Every **10 ms**, the decoder produces a **frame**. Each channel contributes three numbers. The first describes signal strength relative to the background. The other two encode the phase change since the preceding frame, which carries information about the tone’s offset from the channel frequency. The network gets **33 × 3 = 99 values** per frame.

<details>
<summary>Implementation · filters, equations and feature order</summary>

The [frontend](../r8morse/stream.py) takes mono PCM at 8 or 48 kHz. At 48 kHz it applies a causal 241-tap Kaiser FIR (β = 7.5, normalized cutoff 0.15) with 2.5 ms group delay. It retains filtered samples 0, 6, 12, … After `P` input samples, the next block starts at `(-P) % 6`. At 8 kHz this step is skipped.

At 8 kHz each mixer computes `x[n] × exp(−2πi n (AF + offset) / 8000)` with a continuous sample index. Offsets in Hz are `−96 −48 −24 −12 −6 0 6 12 24 48 96`. Three parallel second-order Butterworth low-pass filters have cutoffs of 15, 30 and 60 Hz. Start with zero states and retain outputs 79, 159, … [Filter coefficients](../model/frontend.json).

`V` is the complex 3 × 11 matrix for one frame. Initialize `previous_V = 0` and `floor = 0.03`. The four outer channels of the widest branch update the background estimate.

```text
A = abs(V)
outer = median(A[2, [0, 1, 9, 10]])
floor = 0.98 * floor + 0.02 * max(0.003, outer)
cross = V * conjugate(previous_V)
phase = cross / (abs(cross) + 1e-6)
weight = A / (A + floor)
features = [log1p(A / floor), weight * real(phase), weight * imag(phase)]
previous_V = V
```

A weaker signal reduces the weight of the phase components. Flatten in filter, offset, feature order, with the feature index changing fastest. Use `float64` and `complex128` internally and `float32` for PCM and output features.

</details>

## 2. Inside the network

The **encoder** relates frames over time. The first layer maps each frame’s 99 measurements to 128 values. A convolution combines neighboring frames, then four successive blocks refine each representation using the transmission received so far.

Arrows show the shape of each **tensor**, an array of numbers. For example, `[1, T, 99]` means one recording with `T` frames of 99 values each. One second gives 100 frames. Inside the encoder, that second has shape `[1, 100, 128]`.

![Directed graph of model.onnx from input features to three output heads, with one encoder block expanded](figures/network-en.png)

[View SVG](figures/network-en.svg)

**Each block** contains three modules.

1. **Local self-attention** compares the current frame with itself and up to 128 earlier frames. This gives the network access to the rhythm of marks and gaps. Four attention heads make these comparisons in parallel, each with its own weights.
2. **Temporal convolution** tracks rapid changes at three positions — now, 20 ms ago and 40 ms ago. One example is the sudden drop in tone as the operator releases the key.
3. **Feed-forward layers** combine features within each frame. They expand the representation from 128 to 384 values and project it back to 128.

Arrows around the modules are **residual connections**. At each `+`, the module’s contribution is added to its input. The number of frames stays the same. The full [model.onnx](../model/model.onnx) graph contains **885,951 parameters**.

<details>
<summary>Implementation · operations inside a block</summary>

The projection runs `Linear(99, 128) → SiLU → LayerNorm`. Given the projection `z`, the first convolution produces `z[t] + SiLU(DWConv(z[t−4 … t+8]))`. Each of the 128 channels has its own 13-tap kernel. Out-of-session padding uses zero vectors after projection.

Each of the four blocks runs the following operations.

- **Attention.** After LayerNorm, a joint `128 → 384` projection produces queries, keys and values Q, K, V. Each of four heads has 32 dimensions. For a distance `d` in frames the score is `q·k / √32 − 0.015 d`. Only `0 ≤ d ≤ 128` is allowed. Mask future frames and unfilled history. After softmax, concatenate the weighted values, project to 128 and add the input.
- **Conv.** LayerNorm, depthwise convolution with kernel 3 and dilation 2, then a `128 → 256` projection. Its halves `a` and `b` give `SiLU(a) × sigmoid(b)`. Project the result through `128 → 128` and add the module input.
- **FFN.** `LayerNorm → Linear(128, 384) → SiLU → Linear(384, 128)`. Add half of the result to the input.

The 1.28 s history is per attention layer. Deeper layers receive frames that already carry context from earlier layers.

</details>

## 3. When the first letter appears

Back to `R`. The last dot ends around 550 ms. The first frame where the network favors `R` has a timestamp of **620 ms**. To compute it, the initial convolution uses four previous frames, the frame itself and eight following frames.

![A 13-frame window from 580 to 700 ms with frame 62 highlighted](figures/window-en.png)

[View SVG](figures/window-en.svg)

With 20 ms audio blocks, the letter becomes available after the decoder receives **700 ms** of audio. The difference, `700 − 620 = 80 ms`, is the wait for eight future frames. All four encoder blocks use only current and past representations, so the model incurs that wait once.

From the first dot at 200 ms to the release of `R`, about **half a second** of recorded audio has elapsed. In an application, audio block size, computation and display updates also affect latency.

## 4. How scores become text

After a shared normalization step, three output layers, or **heads**, handle different tasks. Each frame gets a set of scores called logits. These scores do not directly measure the probability that a whole callsign is correct.

| Output | Scores per frame | What they represent |
|---|---:|---|
| CTC | 58 | Which character to emit or whether to skip the frame |
| Key | 1 | Whether the key is down |
| Boundary | 4 | Mark start, mark end, character start and character end |

The operator presses the key three times to send one `R`. The text decoder uses only the **CTC** (Connectionist Temporal Classification) head. Key and Boundary help inspect timing. Neither controls whether a letter is emitted.

![R beats blank at frames 62 and 63. Merging adjacent repeats leaves one R](figures/ctc-en.png)

[View SVG](figures/ctc-en.svg)

The plot shows two of the 58 classes after the `blank` adjustment. This special class means “emit nothing.” On frames 62 and 63, `R` wins. The decoder first merges adjacent repeats and then drops `blank`, in that order.

| Frame choices | After merging | Text |
|---|---|---|
| `blank R R blank` | `blank R blank` | `R` |
| `R R blank R` | `R blank R` | `RR` |
| `R space R` | `R space R` | `R R` |

A space is a separate token, `space`. A gap can therefore separate identical letters without inserting a space in the text.

<details>
<summary>Implementation · vocabulary and streaming CTC</summary>

The [vocabulary](../model/vocabulary.json) contains `blank` at ID 0, space at ID 1, A–Z, digits, punctuation and nine prosigns `<AA> <AR> <AS> <BT> <HH> <KN> <SK> <SN> <SOS>`. Normalization maps `+ = (` to `<AR> <BT> <KN>` respectively and `<VE>` to `<SN>`. Cyrillic is not supported.

Subtract one from the `blank` logit. Choose the highest score, breaking ties by lowest ID. Emit a nonblank ID if it differs from the preceding ID. Remember the current ID even for `blank`. Start at ID 0. There is no callsign lookup or explicit end-of-message token.

</details>

## 5. Streaming or whole-clip decoding

**In streaming mode**, the decoder emits characters as audio arrives. Earlier output stays fixed. If a block ends midway through a dash, the next block continues the same mark.

![Projection, buffer, streaming encoder and the feedback path for 12 state tensors on the next call](figures/stream-en.png)

[View SVG](figures/stream-en.svg)

`F` counts new frames and `N` counts frames ready for output. The buffer supplies 12 extra positions for convolution, four on the left and eight on the right. Separately, each of the four blocks carries three state tensors. A word gap leaves this memory intact.

**For a whole short clip**, the decoder compares up to four text candidates. It can then refine word spacing using pauses in the original audio. This last step preserves the letter sequence. The Python implementation limits this mode to 30 seconds.

Try both modes on [the same recording](../samples/messages.wav). Here the difference is a single space between `CQ` and `DE`.

```python
from r8morse import MorseDecoder

decoder = MorseDecoder(frequency=650)
path = "samples/messages.wav"
print(decoder.decode_file(path))                  # CQDE R8QAU
print(decoder.decode_file(path, mode="offline"))  # CQ DE R8QAU
```

<details>
<summary>Implementation · streaming state and whole-clip search</summary>

Keep filter states, oscillator and decimation phases, the background estimate, previous complex values, residual PCM, the projection buffer, 12 [state tensors](../model/streaming.json) and the previous class. Initialize the buffer with four zero vectors on the left. At the end, pad any partial audio frame with zeros, append eight zero vectors after projection and flush once. [Call order and tensor shapes](INTEGRATION.md).

For a whole clip, apply log-softmax after the same `blank` adjustment. CTC prefix search keeps up to four prefixes, considering `blank` and the three best nonblank classes per frame. Track blank and nonblank endings separately. Combine equivalent paths with log-add-exp.

[Word spacing](../r8morse/timing.py) uses unpadded 8 kHz audio. The algorithm estimates dot length from the envelope after a 58 Hz filter and aligns marks with text. With a target-to-neighbor power ratio of at least 5, passing timing checks and at least 90% sequence agreement, it uses a threshold of 1.65 times the estimated letter gap within aligned spans.

</details>

## 6. Training data

The model learned from synthetic Morse signals and W1AW code practice recordings. Synthetic examples varied in sending speed, spacing and noise level. They included fading, interference from neighboring stations and clips with no target transmission.

During training, R8 Morse AI v1.0 processed **427,200 examples including repeats**. This count includes **4,220 distinct clips** from 59 W1AW recordings. Counted once each, those clips total about **7 h 16 min**.

[Run the examples](../examples/README.md) · [Compare results across signals](../MODEL_CARD.md) · [Integrate the model](INTEGRATION.md)
