#include <jni.h>
#include <stdint.h>
#include <stdlib.h>
#include "tstt.h"

#define OUT_CAP_MIN ((size_t)65536u)
#define OUT_CAP_MAX ((size_t)(4u * 1024u * 1024u))

static size_t compute_out_cap(jsize n_samples) {
    size_t scaled = ((size_t)n_samples) / 2u;
    if (scaled < OUT_CAP_MIN) {
        return OUT_CAP_MIN;
    }
    if (scaled > OUT_CAP_MAX) {
        return OUT_CAP_MAX;
    }
    return scaled;
}

static jstring run_transcribe(JNIEnv *env, jlong handle, jfloatArray pcm, jboolean chunked, jfloat max_chunk_sec) {
    if (handle == 0 || pcm == NULL) {
        return NULL;
    }

    jsize n = (*env)->GetArrayLength(env, pcm);
    if (n == 0) {
        return (*env)->NewStringUTF(env, "");
    }

    size_t out_cap = compute_out_cap(n);
    char *out = (char *)malloc(out_cap);
    if (out == NULL) {
        return NULL;
    }
    out[0] = '\0';

    jfloat *samples = (*env)->GetFloatArrayElements(env, pcm, NULL);
    if (samples == NULL) {
        free(out);
        return NULL;
    }

    tstt_model *m = (tstt_model *)(intptr_t)handle;
    int rc;
    if (chunked) {
        rc = tstt_transcribe_chunked(m, samples, (int)n, (float)max_chunk_sec, out, out_cap);
    } else {
        rc = tstt_transcribe(m, samples, (int)n, out, out_cap);
    }

    (*env)->ReleaseFloatArrayElements(env, pcm, samples, JNI_ABORT);

    if (rc < 0) {
        free(out);
        return NULL;
    }

    jstring result = (*env)->NewStringUTF(env, out);
    free(out);
    return result;
}

JNIEXPORT jlong JNICALL
Java_id_arbo_tstt_TsttEngine_nativeLoad(JNIEnv *env, jclass cls, jstring path, jint threads, jint flags) {
    (void)cls;
    if (path == NULL) {
        return 0;
    }

    const char *cpath = (*env)->GetStringUTFChars(env, path, NULL);
    if (cpath == NULL) {
        return 0;
    }

    tstt_model *m = tstt_load_ex(cpath, (int)flags);
    (*env)->ReleaseStringUTFChars(env, path, cpath);

    if (m == NULL) {
        return 0;
    }

    if (threads > 0) {
        tstt_set_threads(m, (int)threads);
    }

    return (jlong)(intptr_t)m;
}

JNIEXPORT jstring JNICALL
Java_id_arbo_tstt_TsttEngine_nativeTranscribe(JNIEnv *env, jclass cls, jlong handle, jfloatArray pcm) {
    (void)cls;
    return run_transcribe(env, handle, pcm, JNI_FALSE, 0.0f);
}

JNIEXPORT jstring JNICALL
Java_id_arbo_tstt_TsttEngine_nativeTranscribeChunked(JNIEnv *env, jclass cls, jlong handle, jfloatArray pcm, jfloat maxChunkSec) {
    (void)cls;
    return run_transcribe(env, handle, pcm, JNI_TRUE, maxChunkSec);
}

JNIEXPORT jint JNICALL
Java_id_arbo_tstt_TsttEngine_nativeSetThreads(JNIEnv *env, jclass cls, jlong handle, jint threads) {
    (void)env;
    (void)cls;
    if (handle == 0) {
        return 0;
    }
    return (jint)tstt_set_threads((tstt_model *)(intptr_t)handle, (int)threads);
}

JNIEXPORT jstring JNICALL
Java_id_arbo_tstt_TsttEngine_nativeInfo(JNIEnv *env, jclass cls, jlong handle) {
    (void)cls;
    if (handle == 0) {
        return NULL;
    }
    const char *info = tstt_info((tstt_model *)(intptr_t)handle);
    if (info == NULL) {
        return NULL;
    }
    return (*env)->NewStringUTF(env, info);
}

JNIEXPORT void JNICALL
Java_id_arbo_tstt_TsttEngine_nativeFree(JNIEnv *env, jclass cls, jlong handle) {
    (void)env;
    (void)cls;
    if (handle != 0) {
        tstt_free((tstt_model *)(intptr_t)handle);
    }
}
