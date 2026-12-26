# ARBO TSTT Android Integration

Prebuilt Android native libraries (`libtstt.so`) and a minimal Kotlin JNI wrapper for `arbo-tstt-id` speech-to-text models. Supports `arm64-v8a`, `armeabi-v7a`, and `x86_64`, built for `android-24+` with 16 KB page alignment for Android 15+.

## 1. Download and Install

1. Download `arbo-tstt-id-android-jni.zip` from the latest GitHub Actions workflow artifact or GitHub Releases (`android-v*`).
2. Extract and copy the native libraries into your app module:
   - `jniLibs/<abi>/libtstt.so` -> `app/src/main/jniLibs/<abi>/libtstt.so`
3. Copy the Kotlin wrapper into your source tree:
   - `kotlin/id/arbo/tstt/TsttEngine.kt` -> `app/src/main/java/id/arbo/tstt/TsttEngine.kt`
4. If R8/ProGuard minification is enabled, keep the JNI class:
   ```proguard
   -keep class id.arbo.tstt.TsttEngine { *; }
   ```

## 2. Download a `.tstt` Model

Get the model weights from [https://huggingface.co/arbo-team/arbo-tstt-id](https://huggingface.co/arbo-team/arbo-tstt-id):

- `arbo-tstt-id-tiny.q8.tstt` (13.94 MB, Indonesian Conformer-CTC)
- `arbo-tstt-id-en-accurate.q4.tstt` (62.54 MB, bilingual ID/EN FastConformer)
- `arbo-tstt-id-en-accurate.q8rs.tstt` (111.49 MB, bilingual ID/EN FastConformer)

Place the `.tstt` file in `app/src/main/assets/` (for `loadFromAsset`) or in app storage (for `loadFromFile`).

## 3. Kotlin Usage

Input audio must be 16 kHz mono float32 PCM normalized to `[-1f, 1f]`. Run inference off the main thread.

```kotlin
import android.content.Context
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import id.arbo.tstt.TsttEngine
import java.io.File

// Load from app/src/main/assets/
val engine = TsttEngine.loadFromAsset(context, "arbo-tstt-id-tiny.q8.tstt", threads = 4)

// Or load from an existing file on disk
val fileEngine = TsttEngine.loadFromFile(File(context.filesDir, "arbo-tstt-id-en-accurate.q4.tstt"), threads = 4)

// Capture 16 kHz mono PCM16 from AudioRecord and convert to float32
val sampleRate = 16000
val pcm16 = ShortArray(sampleRate * 5)
val minBuf = AudioRecord.getMinBufferSize(
    sampleRate,
    AudioFormat.CHANNEL_IN_MONO,
    AudioFormat.ENCODING_PCM_16BIT
)
val recorder = AudioRecord(
    MediaRecorder.AudioSource.MIC,
    sampleRate,
    AudioFormat.CHANNEL_IN_MONO,
    AudioFormat.ENCODING_PCM_16BIT,
    maxOf(minBuf, pcm16.size * 2)
)
recorder.startRecording()
var offset = 0
while (offset < pcm16.size) {
    val read = recorder.read(pcm16, offset, pcm16.size - offset)
    if (read <= 0) break
    offset += read
}
recorder.stop()
recorder.release()

val pcmFloat = TsttEngine.pcm16ToFloat(pcm16.copyOf(offset))
val shortText = engine.transcribe(pcmFloat)
val longText = engine.transcribeChunked(pcmFloat, maxChunkSec = 20f)

engine.close()
fileEngine.close()
```

## 4. C and FFI Usage

Each `libtstt.so` exports both the JNI symbols and the full public C API (`tstt_*`) declared in `include/tstt.h`, so the same shared library works with Flutter/Dart FFI and C++ consumers via `dlopen` or CMake linking.

## Attribution

- Engine: [spelabs-ai/tstt](https://github.com/spelabs-ai/tstt) (MIT License, see `LICENSE-tstt.txt`)
- Base pretrained weights: NVIDIA NeMo (`nvidia/stt_en_conformer_ctc_small`, `nvidia/parakeet-tdt_ctc-110m`, CC-BY-4.0)
