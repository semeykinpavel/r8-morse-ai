package radio.r8.example

import android.content.res.AssetManager

/** Call on a worker thread. Put model.onnx and clean.f32 in src/main/assets. */
fun decodeExample(assets: AssetManager): String {
    val model = assets.open("model.onnx").use { it.readBytes() }
    val pcm = assets.open("clean.f32").use { MorseDecoder.readPcm(it.readBytes()) }
    return MorseDecoder(model).use { it.decode(pcm, frequency = 650.0) }
}
