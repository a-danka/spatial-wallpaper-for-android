// JNI bridge for dev.spatialwallpaper.render.SplatRenderer.
#include <android/native_window_jni.h>
#include <jni.h>

#include "prune.h"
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
    jdouble values[6] = {stats.gpuMs, stats.cpuMs, stats.projectMs, double(stats.visible), double(stats.status),
                         double(stats.vkResult)};
    env->SetDoubleArrayRegion(statsOut, 0, 6, values);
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

JNIEXPORT void JNICALL Java_dev_spatialwallpaper_render_SplatRenderer_nativeSetFrameOffset(
    JNIEnv*, jclass, jlong handle, jfloat x, jfloat y) {
    fromHandle(handle)->setFrameOffset(x, y);
}

JNIEXPORT void JNICALL Java_dev_spatialwallpaper_render_SplatRenderer_nativeSetFocus(
    JNIEnv*, jclass, jlong handle, jfloat focus) {
    fromHandle(handle)->setFocus(focus);
}

JNIEXPORT void JNICALL Java_dev_spatialwallpaper_render_SplatRenderer_nativeSetHighlight(
    JNIEnv*, jclass, jlong handle, jfloat depth, jfloat strength) {
    fromHandle(handle)->setHighlight(depth, strength);
}

JNIEXPORT void JNICALL Java_dev_spatialwallpaper_render_SplatRenderer_nativeSetHighlightColor(
    JNIEnv*, jclass, jlong handle, jfloat r, jfloat g, jfloat b) {
    fromHandle(handle)->setHighlightColor(r, g, b);
}

JNIEXPORT void JNICALL Java_dev_spatialwallpaper_render_SplatRenderer_nativeSetAlphaCutoff(
    JNIEnv*, jclass, jlong handle, jfloat cutoff) {
    fromHandle(handle)->setAlphaCutoff(cutoff);
}

JNIEXPORT void JNICALL Java_dev_spatialwallpaper_render_SplatRenderer_nativeSetDisplayP3(
    JNIEnv*, jclass, jlong handle, jboolean p3) {
    fromHandle(handle)->setDisplayP3(p3);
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

// Prunes and crops a scene for one framing; eyes are x, y, z triples, edges 3 floats.
// Writes {total, kept, seconds} into statsOut; returns an error or null.
JNIEXPORT jstring JNICALL Java_dev_spatialwallpaper_render_ScenePruner_nativePrune(
    JNIEnv* env, jclass, jstring in, jstring out, jint width, jint height, jfloat zoom, jfloat threshold,
    jfloat focus, jfloat offsetX, jfloat offsetY, jfloatArray eyes, jfloatArray edges, jdoubleArray statsOut) {
    spatial::PruneParams params;
    params.width = width;
    params.height = height;
    params.zoom = zoom;
    params.threshold = threshold;
    params.focus = focus;
    params.offsetX = offsetX;
    params.offsetY = offsetY;
    const jsize ne = env->GetArrayLength(eyes) / 3;
    std::vector<float> e(size_t(ne) * 3);
    env->GetFloatArrayRegion(eyes, 0, ne * 3, e.data());
    for (jsize i = 0; i < ne; ++i) params.eyes.push_back({e[3 * i], e[3 * i + 1], e[3 * i + 2]});
    env->GetFloatArrayRegion(edges, 0, 3, params.edges.data());
    const char* inPath = env->GetStringUTFChars(in, nullptr);
    const char* outPath = env->GetStringUTFChars(out, nullptr);
    spatial::PruneResult r = spatial::pruneScene(inPath, outPath, params);
    env->ReleaseStringUTFChars(in, inPath);
    env->ReleaseStringUTFChars(out, outPath);
    jdouble stats[3] = {double(r.total), double(r.kept), r.seconds};
    env->SetDoubleArrayRegion(statsOut, 0, 3, stats);
    return r.error.empty() ? nullptr : env->NewStringUTF(r.error.c_str());
}

// Hole fractions per view; views are (x, y, z, zoom) quadruples. Writes one float per
// view into fractionsOut; returns an error or null.
JNIEXPORT jstring JNICALL Java_dev_spatialwallpaper_render_ScenePruner_nativeMeasureHoles(
    JNIEnv* env, jclass, jstring in, jint width, jint height, jfloat focus, jfloat offsetX, jfloat offsetY,
    jfloat margin, jfloat holeTransmittance, jfloatArray views, jfloatArray fractionsOut) {
    spatial::HoleParams params;
    params.width = width;
    params.height = height;
    params.focus = focus;
    params.offsetX = offsetX;
    params.offsetY = offsetY;
    params.margin = margin;
    params.holeTransmittance = holeTransmittance;
    const jsize nv = env->GetArrayLength(views) / 4;
    std::vector<float> v(size_t(nv) * 4);
    env->GetFloatArrayRegion(views, 0, nv * 4, v.data());
    for (jsize i = 0; i < nv; ++i) params.views.push_back({{v[4 * i], v[4 * i + 1], v[4 * i + 2]}, v[4 * i + 3]});
    const char* inPath = env->GetStringUTFChars(in, nullptr);
    std::string error;
    std::vector<float> fractions = spatial::measureHoles(inPath, params, error);
    env->ReleaseStringUTFChars(in, inPath);
    if (!error.empty()) return env->NewStringUTF(error.c_str());
    env->SetFloatArrayRegion(fractionsOut, 0, jsize(fractions.size()), fractions.data());
    return nullptr;
}

}  // extern "C"
