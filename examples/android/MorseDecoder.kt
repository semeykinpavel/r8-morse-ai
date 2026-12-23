package radio.r8.example

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.Closeable
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.*

// One clip per decode() call. The ONNX session is reusable.
class MorseDecoder(model: ByteArray) : Closeable {
    private val env = OrtEnvironment.getEnvironment()
    private val session = OrtSession.SessionOptions().use {
        it.setIntraOpNumThreads(1)
        env.createSession(model, it)
    }

    fun decode(pcm: FloatArray, frequency: Double = 650.0): String {
        require(frequency > 250 && frequency < 3000)
        require(pcm.size in 1..80000 && pcm.all { it.isFinite() })
        val data = features(pcm, frequency)
        val frames = data.size / 99
        val shape = longArrayOf(1, frames.toLong(), 99)
        OnnxTensor.createTensor(env, FloatBuffer.wrap(data), shape).use { input ->
            session.run(mapOf("features" to input), setOf("logits")).use { outputs ->
                val logits = (outputs[0] as OnnxTensor).floatBuffer
                check(logits.remaining() == frames * 58)
                var previous = 0
                return buildString {
                    repeat(frames) {
                        var id = 0
                        var best = logits.get() - 1f
                        for (i in 1 until 58) {
                            val score = logits.get()
                            if (score > best) {
                                best = score
                                id = i
                            }
                        }
                        if (id != 0 && id != previous) append(vocab[id])
                        previous = id
                    }
                }
            }
        }
    }

    override fun close() = session.close()

    companion object {
        fun readPcm(bytes: ByteArray): FloatArray {
            require(bytes.size in 4..320000 && bytes.size % 4 == 0)
            val buffer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
            return FloatArray(buffer.remaining()).also { buffer.get(it) }
        }
    }
}

private val offsets = intArrayOf(-96, -48, -24, -12, -6, 0, 6, 12, 24, 48, 96)
private val sos = arrayOf(
    doubleArrayOf(3.4410777561222594e-05, 6.882155512244519e-05, 3.4410777561222594e-05, 1.0, -1.9833395695993392, 0.9834772127095841),
    doubleArrayOf(0.0001365107220938609, 0.0002730214441877218, 0.0001365107220938609, 1.0, -1.9666813852634852, 0.9672274281518607),
    doubleArrayOf(0.0005371697748120568, 0.0010743395496241137, 0.0005371697748120568, 1.0, -1.9333802258799302, 0.9355289049791784)
)
private val vocab = arrayOf("<BLANK>", " ", "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", ".", ",", "?", "'", "/", ")", ":", "-", "\"", "@", "!", "<AA>", "<AR>", "<AS>", "<BT>", "<HH>", "<KN>", "<SK>", "<SN>", "<SOS>")

// One real-valued SOS path. Run separate paths for real and imaginary parts.
private class Bank {
    val value = DoubleArray(33)
    private val s1 = DoubleArray(33)
    private val s2 = DoubleArray(33)
    val previous = DoubleArray(33)

    fun filter(j: Int, x: Double) {
        for (b in 0..2) {
            val i = b * 11 + j
            val c = sos[b]
            value[i] = c[0] * x + s1[i]
            s1[i] = c[1] * x - c[4] * value[i] + s2[i]
            s2[i] = c[2] * x - c[5] * value[i]
        }
    }
}

private fun features(pcm: FloatArray, af: Double): FloatArray {
    val count = (pcm.size + 79) / 80
    val output = FloatArray(count * 99)
    val re = Bank()
    val im = Bank()
    var floor = 0.03
    var pos = 0
    for (n in 0 until count * 80) {
        val x = if (n < pcm.size) pcm[n].toDouble() else 0.0
        for (j in offsets.indices) {
            val angle = -2 * PI * (n / 8000.0) * (af + offsets[j])
            re.filter(j, x * cos(angle))
            im.filter(j, x * sin(angle))
        }
        if (n % 80 != 79) continue
        val outer = listOf(22, 23, 31, 32).map { hypot(re.value[it], im.value[it]) }.sorted()
        floor = 0.98 * floor + 0.02 * max(0.003, (outer[1] + outer[2]) / 2)
        for (i in 0 until 33) {
            val r = re.value[i]
            val m = im.value[i]
            val amp = hypot(r, m)
            val cr = r * re.previous[i] + m * im.previous[i]
            val ci = m * re.previous[i] - r * im.previous[i]
            val weight = amp / (amp + floor) / (hypot(cr, ci) + 1e-6)
            output[pos++] = ln1p(amp / floor).toFloat()
            output[pos++] = (cr * weight).toFloat()
            output[pos++] = (ci * weight).toFloat()
            re.previous[i] = r
            im.previous[i] = m
        }
    }
    return output
}
