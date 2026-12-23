package radio.r8.example

import java.io.File

/** Desktop JVM smoke test. Arguments: model.onnx clip.f32 pitchHz */
fun main(args: Array<String>) {
    require(args.size == 3) { "Expected MODEL.onnx CLIP.f32 AF_HZ" }
    val pcm = MorseDecoder.readPcm(File(args[1]).readBytes())
    MorseDecoder(File(args[0]).readBytes()).use {
        println(it.decode(pcm, args[2].toDouble()))
    }
}
