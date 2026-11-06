#include "prune.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>

#include "camera.h"
#include "renderer.h"

namespace spatial {
namespace {

constexpr int kTile = 16;
constexpr float kMinAlpha = 1.0f / 255.0f;
constexpr float kMaxAlpha = 0.999f;
constexpr float kOpaque = 1e-4f;  // transmittance below which a pixel is done

float halfToFloat(uint16_t h) {
    __fp16 v;
    std::memcpy(&v, &h, sizeof(v));
    return float(v);
}

// One splat as the projection pass needs it (unpacked from .spscene v1).
struct Splat {
    float x, y, z;
    float cov[6];  // xx xy xz yy yz zz in m^2
    float opacity;
};

// Projected splat for one view, as splat_project.comp + splat.frag evaluate it.
struct Projected {
    float cx, cy;     // pixel centre
    float a, b, c;    // conic: power = -0.5 (a dx^2 + c dy^2) - b dx dy
    float opacity;
    int x0, y0, x1, y1;  // pixels whose centres lie in the alpha >= 1/255 ellipse's bound
    bool valid;
};

void project(const Splat& s, const float view[16], float f, float cx0, float cy0, int w, int h, Projected& p) {
    p.valid = false;
    if (s.opacity * 255.0f <= 1.0f) return;
    const float tx = view[0] * s.x + view[4] * s.y + view[8] * s.z + view[12];
    const float ty = view[1] * s.x + view[5] * s.y + view[9] * s.z + view[13];
    const float tz = view[2] * s.x + view[6] * s.y + view[10] * s.z + view[14];
    if (tz < 0.01f) return;
    // T = J W: J the projection Jacobian, W the view rotation (column-major view).
    const float iz = 1.0f / tz;
    const float j00 = f * iz, j02 = -f * tx * iz * iz, j11 = f * iz, j12 = -f * ty * iz * iz;
    float t[2][3];
    for (int col = 0; col < 3; ++col) {
        const float w0 = view[col * 4 + 0], w1 = view[col * 4 + 1], w2 = view[col * 4 + 2];
        t[0][col] = j00 * w0 + j02 * w2;
        t[1][col] = j11 * w1 + j12 * w2;
    }
    const float* c = s.cov;
    const float sigma[3][3] = {{c[0], c[1], c[2]}, {c[1], c[3], c[4]}, {c[2], c[4], c[5]}};
    float ts[2][3];
    for (int r = 0; r < 2; ++r)
        for (int k = 0; k < 3; ++k) ts[r][k] = t[r][0] * sigma[0][k] + t[r][1] * sigma[1][k] + t[r][2] * sigma[2][k];
    const float a = ts[0][0] * t[0][0] + ts[0][1] * t[0][1] + ts[0][2] * t[0][2];
    const float b = ts[0][0] * t[1][0] + ts[0][1] * t[1][1] + ts[0][2] * t[1][2];
    const float cc = ts[1][0] * t[1][0] + ts[1][1] * t[1][1] + ts[1][2] * t[1][2];
    const float det = a * cc - b * b;  // eps2d = 0, as the renderer
    if (det <= 0.0f) return;
    const float extent = std::sqrt(2.0f * std::log(255.0f * s.opacity));
    p.cx = f * tx * iz + cx0;
    p.cy = f * ty * iz + cy0;
    const float ex = extent * std::sqrt(a), ey = extent * std::sqrt(cc);
    p.x0 = std::max(0, int(std::ceil(p.cx - ex - 0.5f)));
    p.x1 = std::min(w - 1, int(std::floor(p.cx + ex - 0.5f)));
    p.y0 = std::max(0, int(std::ceil(p.cy - ey - 0.5f)));
    p.y1 = std::min(h - 1, int(std::floor(p.cy + ey - 0.5f)));
    // The centre's own pixel always counts (see the peak test in the tile loop).
    const int px = int(std::floor(p.cx)), py = int(std::floor(p.cy));
    if (px >= 0 && px < w && py >= 0 && py < h) {
        p.x0 = std::min(p.x0, px); p.x1 = std::max(p.x1, px);
        p.y0 = std::min(p.y0, py); p.y1 = std::max(p.y1, py);
    }
    if (p.x0 > p.x1 || p.y0 > p.y1) return;
    p.a = cc / det;
    p.b = -b / det;
    p.c = a / det;
    p.opacity = s.opacity;
    p.valid = true;
}

void atomicMax(std::atomic<uint32_t>& slot, float value) {
    // Non-negative floats order like their bit patterns.
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    uint32_t seen = slot.load(std::memory_order_relaxed);
    while (bits > seen && !slot.compare_exchange_weak(seen, bits, std::memory_order_relaxed)) {
    }
}

template <typename Fn>
void parallelFor(int n, Fn fn) {
    const int threads = std::max(1, int(std::thread::hardware_concurrency()));
    std::atomic<int> next{0};
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t) {
        pool.emplace_back([&] {
            for (int i = next.fetch_add(1); i < n; i = next.fetch_add(1)) fn(i);
        });
    }
    for (auto& t : pool) t.join();
}

// The scene file as read: header and unpacked splats (file order: back to front).
struct LoadedScene {
    SceneHeader header{};
    std::vector<uint8_t> raw;  // the file, for writing kept splats verbatim
    std::vector<Splat> splats;
};

std::string loadScene(const std::string& in, LoadedScene& scene) {
    if (FILE* fp = std::fopen(in.c_str(), "rb")) {
        std::fseek(fp, 0, SEEK_END);
        scene.raw.resize(size_t(std::ftell(fp)));
        std::fseek(fp, 0, SEEK_SET);
        const size_t got = std::fread(scene.raw.data(), 1, scene.raw.size(), fp);
        std::fclose(fp);
        if (got != scene.raw.size()) return "short read: " + in;
    } else {
        return "cannot open " + in;
    }
    SceneHeader& header = scene.header;
    if (scene.raw.size() < sizeof(header)) return "not a scene: " + in;
    std::memcpy(&header, scene.raw.data(), sizeof(header));
    if (std::memcmp(header.magic, "SPSC", 4) != 0 || header.version != 1) return "not a .spscene v1: " + in;
    const uint32_t n = header.count;
    if (scene.raw.size() < sizeof(header) + size_t(n) * 32) return "truncated: " + in;
    const auto* words = reinterpret_cast<const uint32_t*>(scene.raw.data() + sizeof(header));
    scene.splats.resize(n);
    const float covInv = 1.0f / header.covScale;
    parallelFor(int((n + 4095) / 4096), [&](int block) {
        const uint32_t end = std::min<uint32_t>(n, uint32_t(block + 1) * 4096);
        for (uint32_t i = uint32_t(block) * 4096; i < end; ++i) {
            const uint32_t* w = words + size_t(i) * 8;
            Splat& s = scene.splats[i];
            std::memcpy(&s.x, w, 12);
            for (int k = 0; k < 3; ++k) {
                s.cov[2 * k] = halfToFloat(uint16_t(w[3 + k] & 0xFFFF)) * covInv;
                s.cov[2 * k + 1] = halfToFloat(uint16_t(w[3 + k] >> 16)) * covInv;
            }
            s.opacity = halfToFloat(uint16_t(w[7] >> 16));
        }
    });
    return {};
}

// Buffers reused across views.
struct Workspace {
    std::vector<Projected> proj;
    std::vector<uint32_t> tileStart, tileFill, lists;
};

// Renders one view front to back as the renderer's blending gives: w x h pixels, focal
// length f, principal point (cx0, cy0), looking at depth `focus` from `eye`. Calls
// onSplat(i, most) with a splat's largest alpha * T within a tile (when > 0), and
// onTile(ox, oy, trans) with each 16 x 16 tile's final transmittance.
template <typename SplatFn, typename TileFn>
void renderView(const std::vector<Splat>& splats, float focus, int w, int h, float f, float cx0, float cy0,
                const float eye[3], Workspace& ws, SplatFn onSplat, TileFn onTile) {
    const uint32_t n = uint32_t(splats.size());
    const int tilesX = (w + kTile - 1) / kTile, tilesY = (h + kTile - 1) / kTile, tiles = tilesX * tilesY;
    ws.proj.resize(n);
    ws.tileStart.assign(size_t(tiles) + 1, 0);
    ws.tileFill.resize(tiles);
    float view[16];
    lookAt(eye, focus, view);
    parallelFor(int((n + 4095) / 4096), [&](int block) {
        const uint32_t end = std::min<uint32_t>(n, uint32_t(block + 1) * 4096);
        for (uint32_t i = uint32_t(block) * 4096; i < end; ++i) project(splats[i], view, f, cx0, cy0, w, h, ws.proj[i]);
    });
    // Bin into tiles, keeping file (back-to-front) order within each tile.
    for (uint32_t i = 0; i < n; ++i) {
        const Projected& p = ws.proj[i];
        if (!p.valid) continue;
        for (int ty = p.y0 / kTile; ty <= p.y1 / kTile; ++ty)
            for (int tx = p.x0 / kTile; tx <= p.x1 / kTile; ++tx) ++ws.tileStart[size_t(ty) * tilesX + tx + 1];
    }
    for (int t = 0; t < tiles; ++t) ws.tileStart[t + 1] += ws.tileStart[t];
    ws.lists.resize(ws.tileStart[tiles]);
    std::copy(ws.tileStart.begin(), ws.tileStart.end() - 1, ws.tileFill.begin());
    for (uint32_t i = 0; i < n; ++i) {
        const Projected& p = ws.proj[i];
        if (!p.valid) continue;
        for (int ty = p.y0 / kTile; ty <= p.y1 / kTile; ++ty)
            for (int tx = p.x0 / kTile; tx <= p.x1 / kTile; ++tx) ws.lists[ws.tileFill[size_t(ty) * tilesX + tx]++] = i;
    }

    // Each tile front to back: alpha * T per pixel.
    parallelFor(tiles, [&](int t) {
        const int ox = (t % tilesX) * kTile, oy = (t / tilesX) * kTile;
        float trans[kTile * kTile];
        std::fill(std::begin(trans), std::end(trans), 1.0f);
        int open = std::min(kTile, w - ox) * std::min(kTile, h - oy);
        for (uint32_t k = ws.tileStart[t + 1]; k-- > ws.tileStart[t] && open > 0;) {
            const uint32_t i = ws.lists[k];
            const Projected& p = ws.proj[i];
            float most = 0.0f;
            // Peak test: the splat's full opacity at its centre's pixel. A splat smaller
            // than a pixel can miss every pixel centre at the sampled eyes yet hit one
            // between them, so this keeps it if it is visible there at all.
            const int px = int(std::floor(p.cx)) - ox, py = int(std::floor(p.cy)) - oy;
            if (px >= 0 && px < kTile && py >= 0 && py < kTile) most = std::min(kMaxAlpha, p.opacity) * trans[py * kTile + px];
            const int x0 = std::max(p.x0, ox) - ox, x1 = std::min(p.x1, ox + kTile - 1) - ox;
            const int y0 = std::max(p.y0, oy) - oy, y1 = std::min(p.y1, oy + kTile - 1) - oy;
            for (int y = y0; y <= y1; ++y) {
                const float dy = float(oy + y) + 0.5f - p.cy;
                for (int x = x0; x <= x1; ++x) {
                    float& tr = trans[y * kTile + x];
                    if (tr < kOpaque) continue;
                    const float dx = float(ox + x) + 0.5f - p.cx;
                    const float power = -0.5f * (p.a * dx * dx + p.c * dy * dy) - p.b * dx * dy;
                    if (power > 0.0f) continue;
                    const float alpha = std::min(kMaxAlpha, p.opacity * std::exp(power));
                    if (alpha < kMinAlpha) continue;
                    most = std::max(most, alpha * tr);
                    tr *= 1.0f - alpha;
                    if (tr < kOpaque) --open;
                }
            }
            if (most > 0.0f) onSplat(i, most);
        }
        onTile(ox, oy, trans);
    });
}

}  // namespace

PruneResult pruneScene(const std::string& in, const std::string& out, const PruneParams& params) {
    PruneResult result;
    const auto start = std::chrono::steady_clock::now();
    LoadedScene scene;
    if (std::string err = loadScene(in, scene); !err.empty()) return {err};
    SceneHeader header = scene.header;
    const uint32_t n = header.count;
    const auto* words = reinterpret_cast<const uint32_t*>(scene.raw.data() + sizeof(header));

    const int w = params.width, h = params.height;
    const float cover = std::max(float(w) / float(header.width), float(h) / float(header.height));
    const float f = header.focalPx * cover * params.zoom;
    if (params.focus > 0.0f) header.focus = params.focus;  // framed with, and stored in the output
    std::vector<std::atomic<uint32_t>> best(n);
    for (auto& b : best) b.store(0, std::memory_order_relaxed);
    Workspace ws;
    for (const auto& eye : params.eyes) {
        renderView(scene.splats, header.focus, w, h, f, 0.5f * float(w) - params.offsetX * f / header.focalPx,
                   0.5f * float(h) - params.offsetY * f / header.focalPx, eye.data(), ws,
                   [&](uint32_t i, float most) { atomicMax(best[i], most); },
                   [](int, int, const float*) {});
    }

    uint32_t thresholdBits;
    std::memcpy(&thresholdBits, &params.threshold, sizeof(thresholdBits));
    std::vector<uint8_t> output(sizeof(header));
    output.reserve(sizeof(header) + size_t(n) * 32);
    uint32_t kept = 0;
    for (uint32_t i = 0; i < n; ++i) {
        if (best[i].load(std::memory_order_relaxed) < thresholdBits) continue;
        const auto* src = reinterpret_cast<const uint8_t*>(words + size_t(i) * 8);
        output.insert(output.end(), src, src + 32);
        ++kept;
    }
    header.count = kept;
    header.edgeNearX = params.edges[0];
    header.edgeNearY = params.edges[1];
    header.edgeFarMax = params.edges[2];
    std::memcpy(output.data(), &header, sizeof(header));
    const std::string tmp = out + ".tmp";
    FILE* fp = std::fopen(tmp.c_str(), "wb");
    if (!fp) return {"cannot write " + tmp};
    const bool ok = std::fwrite(output.data(), 1, output.size(), fp) == output.size();
    std::fclose(fp);
    if (!ok || std::rename(tmp.c_str(), out.c_str()) != 0) return {"cannot write " + out};

    result.total = n;
    result.kept = kept;
    result.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return result;
}

std::vector<float> measureHoles(const std::string& in, const HoleParams& params, std::string& error) {
    LoadedScene scene;
    error = loadScene(in, scene);
    if (!error.empty()) return {};
    const SceneHeader& header = scene.header;
    const int w = params.width, h = params.height;
    const float cover = std::max(float(w) / float(header.width), float(h) / float(header.height));
    const float focus = params.focus > 0.0f ? params.focus : header.focus;
    // The inner window: `margin` of each dimension left out, half on each side.
    const int wx0 = int(0.5f * params.margin * float(w)), wx1 = w - wx0;
    const int wy0 = int(0.5f * params.margin * float(h)), wy1 = h - wy0;
    const double windowPx = double(wx1 - wx0) * double(wy1 - wy0);
    std::vector<float> fractions;
    Workspace ws;
    for (const auto& v : params.views) {
        const float f = header.focalPx * cover * v.zoom;
        std::atomic<uint64_t> holes{0};
        renderView(scene.splats, focus, w, h, f, 0.5f * float(w) - params.offsetX * f / header.focalPx,
                   0.5f * float(h) - params.offsetY * f / header.focalPx, v.eye.data(), ws,
                   [](uint32_t, float) {},
                   [&](int ox, int oy, const float* trans) {
                       uint64_t count = 0;
                       for (int y = std::max(oy, wy0); y < std::min(oy + kTile, wy1); ++y)
                           for (int x = std::max(ox, wx0); x < std::min(ox + kTile, wx1); ++x)
                               if (trans[(y - oy) * kTile + (x - ox)] > params.holeTransmittance) ++count;
                       if (count) holes.fetch_add(count, std::memory_order_relaxed);
                   });
        fractions.push_back(float(double(holes.load()) / windowPx));
    }
    return fractions;
}

}  // namespace spatial
