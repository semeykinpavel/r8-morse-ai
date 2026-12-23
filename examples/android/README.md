# Android · Kotlin

[All examples](../README.md) · [Примеры на русском](../README.ru.md)

This is a small integration for an existing Kotlin app. It takes a short recording and returns `CQ TEST`. The decoder runs locally with the CPU execution provider. No microphone permission is needed for the bundled sample.

## Prepare the assets

Run once from the repository root, with the Python requirements installed.

```sh
python examples/prepare_pcm.py --out clean.f32
```

Copy `clean.f32` and [model.onnx](../../model/model.onnx) into `app/src/main/assets/`. The raw sample contains 27,207 mono float32 values, little-endian, at 8 kHz. A WAV file has a header and cannot be substituted directly.

Copy [MorseDecoder.kt](MorseDecoder.kt) and [AndroidExample.kt](AndroidExample.kt) into `app/src/main/java/radio/r8/example/`. Add the dependency in the app's `build.gradle.kts` and sync Gradle.

```kotlin
dependencies {
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.23.2")
}
```

In an Activity with AndroidX lifecycle KTX, run inference away from the main thread.

```kotlin
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import radio.r8.example.decodeExample

// Inside onCreate, after initializing the activity
lifecycleScope.launch {
    val text = withContext(Dispatchers.Default) { decodeExample(assets) }
    android.util.Log.i("R8", text)  // CQ TEST
}
```

For your own data pass a mono `FloatArray` to `MorseDecoder(modelBytes).use { it.decode(pcm, 650.0) }`. Use 1–80,000 finite samples per call. Each call resets the filters. Reuse the session for multiple independent clips and close it after the last call. The filters and vocabulary mirror the v1.0 JSON files. The full graph uses dense attention. This example caps the input at 10 seconds, and actual memory requirements depend on the device. For a live receiver use the [stateful integration](../../docs/INTEGRATION.md).

## Optional desktop JVM test

[Main.kt](Main.kt) is a desktop entry point. Keep it out of the app. With the Kotlin compiler, a compatible standalone Java runtime and the desktop `com.microsoft.onnxruntime:onnxruntime:1.23.2` JAR in the repository root, run the following in PowerShell.

```powershell
kotlinc examples/android/MorseDecoder.kt examples/android/Main.kt -cp onnxruntime-1.23.2.jar -include-runtime -d demo.jar
java -cp "demo.jar;onnxruntime-1.23.2.jar" radio.r8.example.MainKt model/model.onnx clean.f32 650
python examples/verify_native.py java -cp "demo.jar;onnxruntime-1.23.2.jar" radio.r8.example.MainKt
```

On Linux and macOS use a colon between the JAR names. If Windows reports a DLL initialization failure with Android Studio's bundled JVM, try a standalone Java installation with compatible runtime libraries. A desktop run checks the DSP, model and text result. Verify mobile performance and asset loading separately on your target device.
