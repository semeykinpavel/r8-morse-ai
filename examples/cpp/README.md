# C++17 · Decode a short recording

[All examples](../README.md) · [Примеры на русском](../README.ru.md)

[main.cpp](main.cpp) converts 8 kHz mono PCM to 99 features per frame, runs [model.onnx](../../model/model.onnx) and collapses greedy CTC tokens. The SOS coefficients, offsets and token order match the v1.0 config. Python is used only for preparing example audio and running regression checks.

## Build

Use a C++17 compiler, CMake 3.18+ and an unpacked ONNX Runtime 1.23.2 CPU SDK for the target OS and architecture. `ORT_ROOT` must contain `include/onnxruntime_cxx_api.h` and the matching `lib/` directory. The Python wheel alone does not include the C++ headers.

From the repository root, replace the SDK path below with yours.

```sh
cmake -S examples/cpp -B build -DORT_ROOT=/path/to/onnxruntime -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
python examples/prepare_pcm.py --out clean.f32
```

If `clean.f32` already exists from the Android example, reuse it. The converter refuses to overwrite an existing file.

## Run

```sh
./build/r8 model/model.onnx clean.f32 650
python examples/verify_native.py ./build/r8
```

With Visual Studio's multi-configuration generator on Windows, use the Release subdirectory.

```powershell
.\build\Release\r8.exe model/model.onnx clean.f32 650
python examples/verify_native.py .\build\Release\r8.exe
```

Expected output is `CQ TEST` and then `PASS: 12 native cases`. On Windows place the matching `onnxruntime.dll` next to the executable. The CMake target copies it from the SDK. A system DLL found elsewhere may expose an older API.

The argument order is model path, headerless little-endian float32 PCM path and audio pitch in Hz. Use a little-endian host, mono at 8 kHz, one clip from 1 to 80,000 samples. This example bounds the full graph's memory use with a 10-second input limit. It does not carry state across calls. For live audio see the [stateful integration guide](../../docs/INTEGRATION.md).
