// Vulkan renderer for presorted SHARP Gaussian scenes (.spscene v1, see
// tools/convert/spconv/scene.py). Draws one instanced quad per splat back to front;
// no per-frame sorting (PLAN.md §5.2).
#pragma once

#include <android/native_window.h>
#include <vulkan/vulkan.h>

#include <array>
#include <string>
#include <vector>

namespace spatial {

struct SceneHeader {
    char magic[4];
    uint32_t version;
    uint32_t count;
    float focalPx;
    uint32_t width;
    uint32_t height;
    float depthNear;
    float focus;
    float depthFar;
    float maxLateral;
    float maxMedial;
    uint32_t colorSpace;
    float covScale;  // stored covariance = covariance (m^2) * covScale
    // Depths (m) of the splats along the source image's borders, measured before any
    // screen crop removed them; 0 if unknown. They set the wallpaper's overscan.
    float edgeNearX;
    float edgeNearY;
    float edgeFarMax;
};
static_assert(sizeof(SceneHeader) == 64, ".spscene header is 64 bytes");

struct FrameStats {
    double gpuMs = -1.0;      // GPU time of the last completed frame (timestamp queries)
    double projectMs = -1.0;  // ...of which the compute passes (project, scan, compact)
    int64_t visible = -1;     // splats drawn in the last completed frame
    double cpuMs = 0.0;   // CPU time of recordAndSubmit (includes waiting for the GPU)
    // 0: drawn and presented. 1: not drawn, recovered (the swapchain was remade; draw
    // again). 2: not drawn and can't be (device or surface lost): make a new renderer.
    int status = 0;
    int vkResult = 0;     // the failing call's VkResult when status != 0
};

class SplatRenderer {
public:
    // Loads the scene and creates the Vulkan device, swapchain and pipeline. Takes
    // ownership of the window reference (released by destroy/resize), also on failure.
    // Returns an empty string on success, or what failed.
    std::string init(ANativeWindow* window, const std::string& scenePath);
    void destroy();

    // Recreates the swapchain after a surface size change; takes the window reference.
    std::string resize(ANativeWindow* window);

    // Renders one frame with the eye at (x, y, z) metres in scene space, looking at the
    // focus point, and presents it. `zoom` scales the focal length (1 = cover the screen).
    FrameStats draw(float eyeX, float eyeY, float eyeZ, float zoom);

    const SceneHeader& scene() const { return header_; }

    // Splats render at this fraction of the surface resolution, then are upsampled.
    // Free to change between frames.
    std::string setRenderScale(float scale);

    // Cost probes: 0 normal, 1 cull every splat, 2 clamp quads to 1 px, 3 flat fragments.
    void setDebugMode(int mode) { debugMode_ = mode; }
    // Which part of the photo the screen shows: the view's centre moved by (x, y) source
    // pixels from the photo's centre (a principal point shift; the user's framing).
    void setFrameOffset(float x, float y) { frameOffset_[0] = x; frameOffset_[1] = y; }
    // Look-at depth (m); the scene file's header value until set. The app's editor changes
    // it live; a fitted scene already stores the chosen focus in its header.
    void setFocus(float focus) { if (focus > 0.0f) header_.focus = focus; }
    // A band of light over the splats at `depth` (m); strength 0 (none) to 1.
    void setHighlight(float depth, float strength) { highlight_[0] = depth; highlight_[1] = strength; }
    // The highlight's colour, linear RGB (warm white until set).
    void setHighlightColor(float r, float g, float b) { highlightColor_[0] = r; highlightColor_[1] = g; highlightColor_[2] = b; }
    // The splat colours have Display P3 primaries (the photo was P3): converted to sRGB.
    void setDisplayP3(bool p3) { displayP3_ = p3; }
    // Alpha below which a splat draws nothing (its quad ends there). SHARP's is 1/255;
    // 4/255 draws about 20% fewer fragments for an invisible difference (PLAN.md §5.2).
    void setAlphaCutoff(float cutoff) { alphaCutoff_ = cutoff; }
    uint32_t width() const { return extent_.width; }
    uint32_t height() const { return extent_.height; }

private:
    std::string createSwapchain();
    bool recreateSwapchain();  // after VK_ERROR_OUT_OF_DATE_KHR or a suboptimal present
    void destroySwapchain();
    std::string createPipeline();

    SceneHeader header_{};
    ANativeWindow* window_ = nullptr;

    VkInstance instance_ = VK_NULL_HANDLE;
    VkSurfaceKHR surface_ = VK_NULL_HANDLE;
    VkPhysicalDevice physical_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    uint32_t queueFamily_ = 0;
    VkQueue queue_ = VK_NULL_HANDLE;
    float timestampPeriodNs_ = 1.0f;

    VkBuffer splatBuffer_ = VK_NULL_HANDLE;
    VkDeviceMemory splatMemory_ = VK_NULL_HANDLE;
    VkBuffer projectedBuffer_ = VK_NULL_HANDLE;
    VkDeviceMemory projectedMemory_ = VK_NULL_HANDLE;
    VkBuffer blockBuffer_ = VK_NULL_HANDLE;
    VkDeviceMemory blockMemory_ = VK_NULL_HANDLE;
    VkBuffer argsBuffer_ = VK_NULL_HANDLE;
    VkDeviceMemory argsMemory_ = VK_NULL_HANDLE;
    uint32_t* args_ = nullptr;  // mapped VkDrawIndirectCommand
    VkBuffer compactBuffer_ = VK_NULL_HANDLE;
    VkDeviceMemory compactMemory_ = VK_NULL_HANDLE;

    VkSwapchainKHR swapchain_ = VK_NULL_HANDLE;
    VkFormat format_ = VK_FORMAT_UNDEFINED;
    VkExtent2D extent_{};
    VkSurfaceTransformFlagBitsKHR preTransform_ = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    std::vector<VkImage> images_;
    VkExtent2D offscreenExtent_{};
    VkImage offscreen_ = VK_NULL_HANDLE;
    VkDeviceMemory offscreenMemory_ = VK_NULL_HANDLE;
    VkImageView offscreenView_ = VK_NULL_HANDLE;
    VkFramebuffer framebuffer_ = VK_NULL_HANDLE;
    float renderScale_ = 1.0f;
    VkExtent2D activeExtent() const;  // the part of the offscreen target splats render into
    VkRenderPass renderPass_ = VK_NULL_HANDLE;

    VkDescriptorSetLayout setLayout_ = VK_NULL_HANDLE;
    VkDescriptorPool descriptorPool_ = VK_NULL_HANDLE;
    VkDescriptorSet descriptorSet_ = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout_ = VK_NULL_HANDLE;
    VkPipeline pipeline_ = VK_NULL_HANDLE;
    VkPipeline projectPipeline_ = VK_NULL_HANDLE;
    VkPipeline scanPipeline_ = VK_NULL_HANDLE;
    VkPipeline compactPipeline_ = VK_NULL_HANDLE;

    VkCommandPool commandPool_ = VK_NULL_HANDLE;
    VkCommandBuffer commandBuffer_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;
    VkSemaphore acquired_ = VK_NULL_HANDLE;
    VkSemaphore rendered_ = VK_NULL_HANDLE;
    VkQueryPool queryPool_ = VK_NULL_HANDLE;
    bool haveTimestamps_ = false;
    uint64_t frames_ = 0;
    int debugMode_ = 0;
    float frameOffset_[2] = {0.0f, 0.0f};
    float highlight_[2] = {1.0f, 0.0f};
    bool swapchainStale_ = false;
    bool displayP3_ = false;
    float alphaCutoff_ = 4.0f / 255.0f;
    float highlightColor_[3] = {1.0f, 0.95f, 0.85f};  // the last present said the swapchain no longer matches
};

}  // namespace spatial
