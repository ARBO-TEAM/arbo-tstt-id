package id.arbo.tstt

import android.content.Context
import java.io.Closeable
import java.io.File
import java.io.FileOutputStream
import java.io.IOException

/**
 * Offline speech-to-text wrapper around `libtstt.so` (`spelabs-ai/tstt`).
 *
 * Audio inputs must be 16 kHz mono float32 PCM normalized to `[-1f, 1f]`.
 * Tested ARBO `.tstt` models:
 * - `arbo-tstt-id-tiny.q8.tstt` (13.94 MB, Indonesian Conformer-CTC)
 * - `arbo-tstt-id-en-accurate.q4.tstt` (62.54 MB, bilingual ID/EN FastConformer)
 * - `arbo-tstt-id-en-accurate.q8rs.tstt` (111.49 MB, bilingual ID/EN FastConformer)
 */
class TsttEngine private constructor(private var handle: Long) : Closeable {

    fun transcribe(pcm16kMonoFloat: FloatArray): String {
        val h = requireHandle()
        return nativeTranscribe(h, pcm16kMonoFloat)
            ?: throw IllegalStateException("tstt_transcribe failed")
    }

    fun transcribeChunked(pcm16kMonoFloat: FloatArray, maxChunkSec: Float = 20f): String {
        val h = requireHandle()
        return nativeTranscribeChunked(h, pcm16kMonoFloat, maxChunkSec)
            ?: throw IllegalStateException("tstt_transcribe_chunked failed")
    }

    fun setThreads(threads: Int): Int {
        return nativeSetThreads(requireHandle(), threads)
    }

    fun info(): String {
        val h = requireHandle()
        return nativeInfo(h)
            ?: throw IllegalStateException("tstt_info returned null")
    }

    override fun close() {
        val h = handle
        if (h != 0L) {
            handle = 0L
            nativeFree(h)
        }
    }

    private fun requireHandle(): Long {
        val h = handle
        if (h == 0L) {
            throw IllegalStateException("TsttEngine is closed")
        }
        return h
    }

    companion object {
        init {
            System.loadLibrary("tstt")
        }

        fun loadFromFile(file: File, threads: Int = 4, flags: Int = 0): TsttEngine {
            if (!file.isFile) {
                throw IllegalStateException("Model file not found: ${file.absolutePath}")
            }
            val handle = nativeLoad(file.absolutePath, threads, flags)
            if (handle == 0L) {
                throw IllegalStateException("Failed to load model: ${file.absolutePath}")
            }
            return TsttEngine(handle)
        }

        fun loadFromAsset(
            context: Context,
            assetName: String,
            threads: Int = 4,
            flags: Int = 0
        ): TsttEngine {
            val target = File(context.filesDir, assetName)
            val expectedLength = try {
                context.assets.openFd(assetName).use { it.length }
            } catch (_: IOException) {
                -1L
            }

            val upToDate = target.isFile && if (expectedLength >= 0L) {
                target.length() == expectedLength
            } else {
                target.length() > 0L
            }

            if (!upToDate) {
                target.parentFile?.mkdirs()
                val tmp = File(target.parentFile, "${target.name}.tmp")
                try {
                    context.assets.open(assetName).use { input ->
                        FileOutputStream(tmp).use { output ->
                            input.copyTo(output)
                            output.fd.sync()
                        }
                    }
                    if (target.exists() && !target.delete()) {
                        throw IOException("Failed to replace existing asset file: ${target.absolutePath}")
                    }
                    if (!tmp.renameTo(target)) {
                        throw IOException("Failed to move asset file to: ${target.absolutePath}")
                    }
                } catch (e: IOException) {
                    tmp.delete()
                    throw e
                }
            }

            return loadFromFile(target, threads = threads, flags = flags)
        }

        fun pcm16ToFloat(pcm16: ShortArray): FloatArray {
            val scale = 1f / 32768f
            val out = FloatArray(pcm16.size)
            for (i in pcm16.indices) {
                out[i] = pcm16[i] * scale
            }
            return out
        }

        @JvmStatic
        private external fun nativeLoad(path: String, threads: Int, flags: Int): Long

        @JvmStatic
        private external fun nativeTranscribe(handle: Long, pcm: FloatArray): String?

        @JvmStatic
        private external fun nativeTranscribeChunked(
            handle: Long,
            pcm: FloatArray,
            maxChunkSec: Float
        ): String?

        @JvmStatic
        private external fun nativeSetThreads(handle: Long, threads: Int): Int

        @JvmStatic
        private external fun nativeInfo(handle: Long): String?

        @JvmStatic
        private external fun nativeFree(handle: Long)
    }
}
