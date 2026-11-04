// JNI bridge for dev.spatialwallpaper.render.SplatRenderer.
#include <android/native_window_jni.h>
#include <jni.h>

#include "renderer.h"

using spatial::SplatRenderer;

namespace {

SplatRenderer* fromHandle(jlong handle) { return reinterpret_cast<SplatRenderer*>(handle); }

}  // namespace

extern "C" {

// Returns a handle, or 0 with the error written to errorOut[0].
JNIEXPORT jlong JNICALL Java_dev_spatialwallpaper_render_SplatRenderer_nativeCreate(
    JNIEnv* env, jclass, jobject surface, jstring scenePath, jobjectArray errorOut) {
    ANativeWindow* window = ANativeWindow_fromSurface(env, surface);
    const char* path = env->GetStringUTFChars(scenePath, nullptr);
    auto* renderer = new SplatRenderer();
    std::string err = renderer->init(window, path);
    env->ReleaseStringUTFChars(scenePath, path);
    if (!err.empty()) {
        renderer->destroy();  // releases the window reference
        delete renderer;
        env->SetObjectArrayElement(errorOut, 0, env->NewStringUTF(err.c_str()));
        return 0;
    }
    return reinterpret_cast<jlong>(renderer);
}

JNIEXPORT jstring JNICALL Java_dev_spatialwallpaper_render_SplatRenderer_nativeResize(
    JNIEnv* env, jclass, jlong handle, jobject surface) {
    ANativeWindow* window = ANativeWindow_fromSurface(env, surface);
    std::string err = fromHandle(handle)->resize(window);  // takes the reference
    return err.empty() ? nullptr : env->NewStringUTF(err.c_str());
}

// Writes {gpuMs, cpuMs, projectMs, visible} into statsOut.
JNIEXPORT void JNICALL Java_dev_spatialwallpaper_render_SplatRenderer_nativeDraw(
    JNIEnv* env, jclass, jlong handle, jfloat x, jfloat y, jfloat z, jfloat zoom, jdoubleArray statsOut) {
    spatial::FrameStats stats = fromHandle(handle)->draw(x, y, z, zoom);
    jdouble values[4] = {stats.gpuMs, stats.cpuMs, stats.projectMs, double(stats.visible)};
    env->SetDoubleArrayRegion(statsOut, 0, 4, values);
}

// {count, focalPx, width, height, near, focus, far, maxLateral, maxMedial, fbWidth, fbHeight}
JNIEXPORT jfloatArray JNICALL Java_dev_spatialwallpaper_render_SplatRenderer_nativeSceneInfo(
    JNIEnv* env, jclass, jlong handle) {
    SplatRenderer* r = fromHandle(handle);
    const auto& h = r->scene();
    jfloat values[11] = {float(h.count), h.focalPx, float(h.width), float(h.height), h.depthNear, h.focus,
                         h.depthFar, h.maxLateral, h.maxMedial, float(r->width()), float(r->height())};
    jfloatArray out = env->NewFloatArray(11);
    env->SetFloatArrayRegion(out, 0, 11, values);
    return out;
}

JNIEXPORT jstring JNICALL Java_dev_spatialwallpaper_render_SplatRenderer_nativeSetRenderScale(
    JNIEnv* env, jclass, jlong handle, jfloat scale) {
    std::string err = fromHandle(handle)->setRenderScale(scale);
    return err.empty() ? nullptr : env->NewStringUTF(err.c_str());
}

JNIEXPORT void JNICALL Java_dev_spatialwallpaper_render_SplatRenderer_nativeSetDebugMode(
    JNIEnv*, jclass, jlong handle, jint mode) {
    fromHandle(handle)->setDebugMode(mode);
}

JNIEXPORT void JNICALL Java_dev_spatialwallpaper_render_SplatRenderer_nativeDestroy(JNIEnv*, jclass, jlong handle) {
    SplatRenderer* r = fromHandle(handle);
    r->destroy();
    delete r;
}

}  // extern "C"
