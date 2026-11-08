#include "renderer.h"

#include "camera.h"

#include <android/log.h>
#include <vulkan/vulkan_android.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace spatial {
namespace {

constexpr uint32_t kVertSpv[] =
#include "splat.vert.inc"
    ;
constexpr uint32_t kFragSpv[] =
#include "splat.frag.inc"
    ;
constexpr uint32_t kProjectSpv[] =
#include "splat_project.comp.inc"
    ;
constexpr uint32_t kScanSpv[] =
#include "splat_scan.comp.inc"
    ;
constexpr uint32_t kCompactSpv[] =
#include "splat_compact.comp.inc"
    ;

constexpr size_t kSplatBytes = 32;      // .spscene v1, see scene.py
constexpr size_t kProjectedBytes = 48;  // struct Projected, shaders/common.glsl
constexpr uint32_t kProjectGroup = 256;   // kGroup, shaders/common.glsl
constexpr uint32_t kBindings = 5;         // splats, projected, block counts, draw args, compact
constexpr VkFormat kOffscreenFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
constexpr VkShaderStageFlags kPushStages = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_COMPUTE_BIT;

#define LOG_TAG "SpatialRender"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)

#define VK_TRY(call)                                                        \
    do {                                                                    \
        VkResult r_ = (call);                                               \
        if (r_ != VK_SUCCESS) return std::string(#call) + " failed: " + std::to_string(r_); \
    } while (0)

// Creates a buffer bound to fresh memory with the given properties.
VkResult makeBuffer(VkDevice device, VkPhysicalDevice physical, VkDeviceSize size, VkBufferUsageFlags usage,
                    VkMemoryPropertyFlags props, VkBuffer* buffer, VkDeviceMemory* memory) {
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = size;
    bci.usage = usage;
    VkResult r = vkCreateBuffer(device, &bci, nullptr, buffer);
    if (r != VK_SUCCESS) return r;
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(device, *buffer, &req);
    VkPhysicalDeviceMemoryProperties memProps;
    vkGetPhysicalDeviceMemoryProperties(physical, &memProps);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = UINT32_MAX;
    for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i) {
        if ((req.memoryTypeBits & (1u << i)) && (memProps.memoryTypes[i].propertyFlags & props) == props) {
            mai.memoryTypeIndex = i;
            break;
        }
    }
    if (mai.memoryTypeIndex == UINT32_MAX) return VK_ERROR_FEATURE_NOT_PRESENT;
    r = vkAllocateMemory(device, &mai, nullptr, memory);
    if (r != VK_SUCCESS) return r;
    return vkBindBufferMemory(device, *buffer, *memory, 0);
}

struct PushConstants {
    float view[16];       // column-major
    float intrinsics[4];  // fx, fy, cx, cy
    float viewport[4];    // width, height, eps2d, splat count
    float debug[4];       // x: 0 normal, 1 cull all, 2 tiny quads, 3 flat fragment; y: 1 / covariance scale;
                          // z, w: highlight depth and strength
    float color[4];       // x: 1 if the splat colours have Display P3 primaries
};
static_assert(sizeof(PushConstants) <= 128, "push constants: 128 bytes guaranteed");

uint32_t findMemoryType(VkPhysicalDevice physical, uint32_t bits, VkMemoryPropertyFlags flags) {
    VkPhysicalDeviceMemoryProperties props;
    vkGetPhysicalDeviceMemoryProperties(physical, &props);
    for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) && (props.memoryTypes[i].propertyFlags & flags) == flags) return i;
    }
    return UINT32_MAX;
}

}  // namespace

std::string SplatRenderer::init(ANativeWindow* window, const std::string& scenePath) {
    window_ = window;

    // Scene file.
    FILE* f = std::fopen(scenePath.c_str(), "rb");
    if (!f) return "cannot open " + scenePath;
    std::array<char, 64> raw{};
    if (std::fread(raw.data(), 1, raw.size(), f) != raw.size()) {
        std::fclose(f);
        return "short header in " + scenePath;
    }
    std::memcpy(&header_, raw.data(), sizeof(header_));
    if (std::memcmp(header_.magic, "SPSC", 4) != 0 || header_.version != 1) {
        std::fclose(f);
        return "not a v1 .spscene (re-run spconv scene): " + scenePath;
    }
    const VkDeviceSize splatBytes = VkDeviceSize(header_.count) * kSplatBytes;

    // Instance, surface, device.
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "spatial-wallpaper";
    app.apiVersion = VK_API_VERSION_1_1;
    const char* instanceExt[] = {VK_KHR_SURFACE_EXTENSION_NAME, VK_KHR_ANDROID_SURFACE_EXTENSION_NAME};
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    ici.enabledExtensionCount = 2;
    ici.ppEnabledExtensionNames = instanceExt;
    VK_TRY(vkCreateInstance(&ici, nullptr, &instance_));

    VkAndroidSurfaceCreateInfoKHR sci{VK_STRUCTURE_TYPE_ANDROID_SURFACE_CREATE_INFO_KHR};
    sci.window = window_;
    VK_TRY(vkCreateAndroidSurfaceKHR(instance_, &sci, nullptr, &surface_));

    uint32_t count = 0;
    vkEnumeratePhysicalDevices(instance_, &count, nullptr);
    if (count == 0) return "no Vulkan device";
    std::vector<VkPhysicalDevice> devices(count);
    vkEnumeratePhysicalDevices(instance_, &count, devices.data());
    physical_ = devices[0];
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(physical_, &props);
    timestampPeriodNs_ = props.limits.timestampPeriod;
    LOGI("GPU %s, Vulkan %u.%u", props.deviceName, VK_API_VERSION_MAJOR(props.apiVersion),
         VK_API_VERSION_MINOR(props.apiVersion));

    vkGetPhysicalDeviceQueueFamilyProperties(physical_, &count, nullptr);
    std::vector<VkQueueFamilyProperties> families(count);
    vkGetPhysicalDeviceQueueFamilyProperties(physical_, &count, families.data());
    queueFamily_ = UINT32_MAX;
    for (uint32_t i = 0; i < count; ++i) {
        VkBool32 present = VK_FALSE;
        vkGetPhysicalDeviceSurfaceSupportKHR(physical_, i, surface_, &present);
        if ((families[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) && present) {
            queueFamily_ = i;
            haveTimestamps_ = families[i].timestampValidBits > 0;
            break;
        }
    }
    if (queueFamily_ == UINT32_MAX) return "no graphics+present queue";

    float priority = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = queueFamily_;
    qci.queueCount = 1;
    qci.pQueuePriorities = &priority;
    const char* deviceExt[] = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 1;
    dci.ppEnabledExtensionNames = deviceExt;
    VK_TRY(vkCreateDevice(physical_, &dci, nullptr, &device_));
    vkGetDeviceQueue(device_, queueFamily_, 0, &queue_);

    // Command pool, sync, timestamps.
    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = queueFamily_;
    VK_TRY(vkCreateCommandPool(device_, &cpci, nullptr, &commandPool_));
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = commandPool_;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VK_TRY(vkAllocateCommandBuffers(device_, &cbai, &commandBuffer_));
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    VK_TRY(vkCreateFence(device_, &fci, nullptr, &fence_));
    VkSemaphoreCreateInfo semci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    VK_TRY(vkCreateSemaphore(device_, &semci, nullptr, &acquired_));
    VK_TRY(vkCreateSemaphore(device_, &semci, nullptr, &rendered_));
    if (haveTimestamps_) {
        VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qpci.queryCount = 3;
        VK_TRY(vkCreateQueryPool(device_, &qpci, nullptr, &queryPool_));
    }

    // Splat buffer: stream the file through a host-visible staging buffer into
    // device-local memory.
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = splatBytes;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VK_TRY(vkCreateBuffer(device_, &bci, nullptr, &splatBuffer_));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(device_, splatBuffer_, &req);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = findMemoryType(physical_, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VK_TRY(vkAllocateMemory(device_, &mai, nullptr, &splatMemory_));
    VK_TRY(vkBindBufferMemory(device_, splatBuffer_, splatMemory_, 0));

    VkBuffer staging = VK_NULL_HANDLE;
    VkDeviceMemory stagingMemory = VK_NULL_HANDLE;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    VK_TRY(vkCreateBuffer(device_, &bci, nullptr, &staging));
    vkGetBufferMemoryRequirements(device_, staging, &req);
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = findMemoryType(physical_, req.memoryTypeBits,
                                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VK_TRY(vkAllocateMemory(device_, &mai, nullptr, &stagingMemory));
    VK_TRY(vkBindBufferMemory(device_, staging, stagingMemory, 0));
    void* mapped = nullptr;
    VK_TRY(vkMapMemory(device_, stagingMemory, 0, splatBytes, 0, &mapped));
    const size_t read = std::fread(mapped, 1, splatBytes, f);
    std::fclose(f);
    vkUnmapMemory(device_, stagingMemory);
    if (read != splatBytes) return "short splat data in " + scenePath;

    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(commandBuffer_, &begin);
    VkBufferCopy copy{0, 0, splatBytes};
    vkCmdCopyBuffer(commandBuffer_, staging, splatBuffer_, 1, &copy);
    vkEndCommandBuffer(commandBuffer_);
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &commandBuffer_;
    VK_TRY(vkQueueSubmit(queue_, 1, &submit, VK_NULL_HANDLE));
    vkQueueWaitIdle(queue_);
    vkDestroyBuffer(device_, staging, nullptr);
    vkFreeMemory(device_, stagingMemory, nullptr);
    LOGI("uploaded %u splats (%.0f MB)", header_.count, splatBytes / 1048576.0);

    // Per-frame compute outputs: projected splats (all), visible counts per workgroup
    // (scanned in place into offsets), indirect draw arguments (host-visible, so the
    // visible count can be reported), and the compacted visible splats.
    const VkDeviceSize projectedBytes = VkDeviceSize(header_.count) * kProjectedBytes;
    const uint32_t blocks = (header_.count + kProjectGroup - 1) / kProjectGroup;
    VK_TRY(makeBuffer(device_, physical_, projectedBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &projectedBuffer_, &projectedMemory_));
    VK_TRY(makeBuffer(device_, physical_, VkDeviceSize(blocks) * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &blockBuffer_, &blockMemory_));
    VK_TRY(makeBuffer(device_, physical_, 4 * sizeof(uint32_t),
                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &argsBuffer_,
                      &argsMemory_));
    VK_TRY(vkMapMemory(device_, argsMemory_, 0, VK_WHOLE_SIZE, 0, reinterpret_cast<void**>(&args_)));
    VK_TRY(makeBuffer(device_, physical_, projectedBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &compactBuffer_, &compactMemory_));

    // One descriptor set for all passes; bindings as in the shaders.
    VkDescriptorSetLayoutBinding bindings[kBindings] = {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, kPushStages, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci.bindingCount = kBindings;
    dslci.pBindings = bindings;
    VK_TRY(vkCreateDescriptorSetLayout(device_, &dslci, nullptr, &setLayout_));
    VkDescriptorPoolSize poolSize{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kBindings};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 1;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &poolSize;
    VK_TRY(vkCreateDescriptorPool(device_, &dpci, nullptr, &descriptorPool_));
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = descriptorPool_;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &setLayout_;
    VK_TRY(vkAllocateDescriptorSets(device_, &dsai, &descriptorSet_));
    VkDescriptorBufferInfo dbi[kBindings] = {
        {splatBuffer_, 0, VK_WHOLE_SIZE},   {projectedBuffer_, 0, VK_WHOLE_SIZE}, {blockBuffer_, 0, VK_WHOLE_SIZE},
        {argsBuffer_, 0, VK_WHOLE_SIZE}, {compactBuffer_, 0, VK_WHOLE_SIZE},
    };
    VkWriteDescriptorSet writes[kBindings]{};
    for (uint32_t b = 0; b < kBindings; ++b) {
        writes[b].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[b].dstSet = descriptorSet_;
        writes[b].dstBinding = b;
        writes[b].descriptorCount = 1;
        writes[b].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[b].pBufferInfo = &dbi[b];
    }
    vkUpdateDescriptorSets(device_, kBindings, writes, 0, nullptr);

    std::string err = createSwapchain();
    if (!err.empty()) return err;
    return createPipeline();
}

std::string SplatRenderer::createSwapchain() {
    VkSurfaceCapabilitiesKHR caps;
    VK_TRY(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physical_, surface_, &caps));
    extent_ = caps.currentExtent;
    if (extent_.width == UINT32_MAX) {
        extent_ = {uint32_t(ANativeWindow_getWidth(window_)), uint32_t(ANativeWindow_getHeight(window_))};
    }
    preTransform_ = caps.currentTransform;
    // Render in the buffer's native orientation; swap axes if the surface is rotated.
    if (preTransform_ & (VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR | VK_SURFACE_TRANSFORM_ROTATE_270_BIT_KHR)) {
        preTransform_ = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    }

    uint32_t count = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(physical_, surface_, &count, nullptr);
    std::vector<VkSurfaceFormatKHR> formats(count);
    vkGetPhysicalDeviceSurfaceFormatsKHR(physical_, surface_, &count, formats.data());
    // sRGB formats blend in linear light and encode on store, matching SHARP.
    VkSurfaceFormatKHR chosen = formats[0];
    for (const auto& f : formats) {
        if (f.format == VK_FORMAT_R8G8B8A8_SRGB || f.format == VK_FORMAT_B8G8R8A8_SRGB) {
            chosen = f;
            break;
        }
    }
    format_ = chosen.format;
    VkFormatProperties fp;
    vkGetPhysicalDeviceFormatProperties(physical_, kOffscreenFormat, &fp);
    if (!(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_SRC_BIT) ||
        !(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) ||
        !(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT)) {
        return "RGBA16F can't be a blended attachment and linear blit source";
    }
    if (!(caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_DST_BIT)) return "swapchain can't be a blit target";

    VkCompositeAlphaFlagBitsKHR alpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    if (!(caps.supportedCompositeAlpha & alpha)) alpha = VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR;

    VkSwapchainCreateInfoKHR sci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    sci.surface = surface_;
    sci.minImageCount = std::max(caps.minImageCount, 3u);
    if (caps.maxImageCount) sci.minImageCount = std::min(sci.minImageCount, caps.maxImageCount);
    sci.imageFormat = chosen.format;
    sci.imageColorSpace = chosen.colorSpace;
    sci.imageExtent = extent_;
    sci.imageArrayLayers = 1;
    sci.imageUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    sci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    sci.preTransform = caps.currentTransform;
    sci.compositeAlpha = alpha;
    sci.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    sci.clipped = VK_TRUE;
    sci.oldSwapchain = swapchain_;
    VkSwapchainKHR next = VK_NULL_HANDLE;
    VK_TRY(vkCreateSwapchainKHR(device_, &sci, nullptr, &next));
    if (swapchain_) vkDestroySwapchainKHR(device_, swapchain_, nullptr);
    swapchain_ = next;

    if (!renderPass_) {
        VkAttachmentDescription color{};
        color.format = kOffscreenFormat;
        color.samples = VK_SAMPLE_COUNT_1_BIT;
        color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        color.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        color.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        color.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        color.finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        VkAttachmentReference ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkSubpassDescription subpass{};
        subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        subpass.colorAttachmentCount = 1;
        subpass.pColorAttachments = &ref;
        VkSubpassDependency dep{};
        dep.srcSubpass = VK_SUBPASS_EXTERNAL;
        dep.dstSubpass = 0;
        dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        dep.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        dep.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;  // previous frame's blit
        dep.srcStageMask |= VK_PIPELINE_STAGE_TRANSFER_BIT;
        dep.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        // ...and the blit after the pass must see the colour writes.
        VkSubpassDependency toBlit{};
        toBlit.srcSubpass = 0;
        toBlit.dstSubpass = VK_SUBPASS_EXTERNAL;
        toBlit.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        toBlit.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        toBlit.dstStageMask = VK_PIPELINE_STAGE_TRANSFER_BIT;
        toBlit.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        const VkSubpassDependency deps[2] = {dep, toBlit};
        VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
        rpci.attachmentCount = 1;
        rpci.pAttachments = &color;
        rpci.subpassCount = 1;
        rpci.pSubpasses = &subpass;
        rpci.dependencyCount = 2;
        rpci.pDependencies = deps;
        VK_TRY(vkCreateRenderPass(device_, &rpci, nullptr, &renderPass_));
    }

    vkGetSwapchainImagesKHR(device_, swapchain_, &count, nullptr);
    images_.resize(count);
    vkGetSwapchainImagesKHR(device_, swapchain_, &count, images_.data());

    // Offscreen fp16 target as large as the swapchain: splats blend into its top-left
    // renderScale_ part (linear light, PLAN.md §5.2), then a filtered blit upsamples that
    // into the sRGB swapchain. Allocating it at full size makes the scale a per-frame
    // choice: the wallpaper renders reduced while moving and one sharp frame when still.
    offscreenExtent_ = extent_;
    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = kOffscreenFormat;
    ici.extent = {offscreenExtent_.width, offscreenExtent_.height, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VK_TRY(vkCreateImage(device_, &ici, nullptr, &offscreen_));
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(device_, offscreen_, &req);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = findMemoryType(physical_, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VK_TRY(vkAllocateMemory(device_, &mai, nullptr, &offscreenMemory_));
    VK_TRY(vkBindImageMemory(device_, offscreen_, offscreenMemory_, 0));
    VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    ivci.image = offscreen_;
    ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    ivci.format = kOffscreenFormat;
    ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VK_TRY(vkCreateImageView(device_, &ivci, nullptr, &offscreenView_));
    VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
    fbci.renderPass = renderPass_;
    fbci.attachmentCount = 1;
    fbci.pAttachments = &offscreenView_;
    fbci.width = offscreenExtent_.width;
    fbci.height = offscreenExtent_.height;
    fbci.layers = 1;
    VK_TRY(vkCreateFramebuffer(device_, &fbci, nullptr, &framebuffer_));
    LOGI("swapchain %ux%u format %d, %zu images, transform %d", extent_.width, extent_.height, format_,
         images_.size(), caps.currentTransform);
    return {};
}

void SplatRenderer::destroySwapchain() {
    if (framebuffer_) vkDestroyFramebuffer(device_, framebuffer_, nullptr);
    if (offscreenView_) vkDestroyImageView(device_, offscreenView_, nullptr);
    if (offscreen_) vkDestroyImage(device_, offscreen_, nullptr);
    if (offscreenMemory_) vkFreeMemory(device_, offscreenMemory_, nullptr);
    framebuffer_ = VK_NULL_HANDLE;
    offscreenView_ = VK_NULL_HANDLE;
    offscreen_ = VK_NULL_HANDLE;
    offscreenMemory_ = VK_NULL_HANDLE;
    images_.clear();
}

std::string SplatRenderer::setRenderScale(float scale) {
    scale = std::clamp(scale, 0.1f, 1.0f);
    renderScale_ = scale;  // takes effect on the next draw; nothing to recreate
    return {};
}

VkExtent2D SplatRenderer::activeExtent() const {
    return {std::max(1u, uint32_t(extent_.width * renderScale_ + 0.5f)),
            std::max(1u, uint32_t(extent_.height * renderScale_ + 0.5f))};
}

std::string SplatRenderer::createPipeline() {
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    VkShaderModule vert, frag;
    smci.codeSize = sizeof(kVertSpv);
    smci.pCode = kVertSpv;
    VK_TRY(vkCreateShaderModule(device_, &smci, nullptr, &vert));
    smci.codeSize = sizeof(kFragSpv);
    smci.pCode = kFragSpv;
    VK_TRY(vkCreateShaderModule(device_, &smci, nullptr, &frag));

    VkPushConstantRange range{kPushStages, 0, sizeof(PushConstants)};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &setLayout_;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &range;
    VK_TRY(vkCreatePipelineLayout(device_, &plci, nullptr, &pipelineLayout_));

    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vert;
    stages[0].pName = "main";
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = frag;
    stages[1].pName = "main";

    VkPipelineVertexInputStateCreateInfo vertexInput{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo assembly{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
    VkPipelineViewportStateCreateInfo viewport{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    viewport.viewportCount = 1;
    viewport.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo raster{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    raster.polygonMode = VK_POLYGON_MODE_FILL;
    raster.cullMode = VK_CULL_MODE_NONE;
    raster.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo multisample{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    // Premultiplied "over", drawn back to front.
    VkPipelineColorBlendAttachmentState blend{};
    blend.blendEnable = VK_TRUE;
    blend.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
    blend.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    blend.colorBlendOp = VK_BLEND_OP_ADD;
    blend.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    blend.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    blend.alphaBlendOp = VK_BLEND_OP_ADD;
    blend.colorWriteMask = 0xF;
    VkPipelineColorBlendStateCreateInfo blendState{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    blendState.attachmentCount = 1;
    blendState.pAttachments = &blend;
    VkDynamicState dynamics[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dynamic.dynamicStateCount = 2;
    dynamic.pDynamicStates = dynamics;

    VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    gpci.stageCount = 2;
    gpci.pStages = stages;
    gpci.pVertexInputState = &vertexInput;
    gpci.pInputAssemblyState = &assembly;
    gpci.pViewportState = &viewport;
    gpci.pRasterizationState = &raster;
    gpci.pMultisampleState = &multisample;
    gpci.pColorBlendState = &blendState;
    gpci.pDynamicState = &dynamic;
    gpci.layout = pipelineLayout_;
    gpci.renderPass = renderPass_;
    VkResult r = vkCreateGraphicsPipelines(device_, VK_NULL_HANDLE, 1, &gpci, nullptr, &pipeline_);
    vkDestroyShaderModule(device_, vert, nullptr);
    vkDestroyShaderModule(device_, frag, nullptr);
    if (r != VK_SUCCESS) return "vkCreateGraphicsPipelines failed: " + std::to_string(r);

    struct Compute {
        const uint32_t* code;
        size_t bytes;
        VkPipeline* pipeline;
    };
    const Compute computes[] = {
        {kProjectSpv, sizeof(kProjectSpv), &projectPipeline_},
        {kScanSpv, sizeof(kScanSpv), &scanPipeline_},
        {kCompactSpv, sizeof(kCompactSpv), &compactPipeline_},
    };
    for (const Compute& c : computes) {
        VkShaderModule module;
        smci.codeSize = c.bytes;
        smci.pCode = c.code;
        VK_TRY(vkCreateShaderModule(device_, &smci, nullptr, &module));
        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = module;
        cpci.stage.pName = "main";
        cpci.layout = pipelineLayout_;
        r = vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &cpci, nullptr, c.pipeline);
        vkDestroyShaderModule(device_, module, nullptr);
        if (r != VK_SUCCESS) return "vkCreateComputePipelines failed: " + std::to_string(r);
    }
    return {};
}

std::string SplatRenderer::resize(ANativeWindow* window) {
    if (window_ && window_ != window) ANativeWindow_release(window_);
    window_ = window;
    vkDeviceWaitIdle(device_);
    destroySwapchain();
    return createSwapchain();
}

bool SplatRenderer::recreateSwapchain() {
    vkDeviceWaitIdle(device_);
    destroySwapchain();
    const std::string err = createSwapchain();
    if (!err.empty()) LOGI("swapchain recreation failed: %s", err.c_str());
    swapchainStale_ = false;
    return err.empty();
}

FrameStats SplatRenderer::draw(float eyeX, float eyeY, float eyeZ, float zoom) {
    FrameStats stats;
    const auto cpuStart = std::chrono::steady_clock::now();
    // Every failure is reported (status) rather than skipped silently: a frame that never
    // presents leaves the last image on screen, and the wallpaper looked frozen for good.
    auto fail = [&stats](int status, VkResult r, const char* what) {
        stats.status = status;
        stats.vkResult = int(r);
        LOGI("frame not drawn: %s returned %d%s", what, int(r), status == 2 ? " (renderer must be remade)" : "");
        return stats;
    };
    VkResult waited = vkWaitForFences(device_, 1, &fence_, VK_TRUE, UINT64_MAX);
    if (waited != VK_SUCCESS) return fail(2, waited, "vkWaitForFences");
    if (swapchainStale_ || !swapchain_) {
        if (!recreateSwapchain()) return fail(2, VK_ERROR_OUT_OF_DATE_KHR, "createSwapchain");
    }

    // The previous frame has finished: read its GPU time.
    if (haveTimestamps_ && frames_ > 0) {
        uint64_t ts[3];
        if (vkGetQueryPoolResults(device_, queryPool_, 0, 3, sizeof(ts), ts, sizeof(uint64_t),
                                  VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
            stats.gpuMs = double(ts[2] - ts[0]) * timestampPeriodNs_ / 1e6;
            stats.projectMs = double(ts[1] - ts[0]) * timestampPeriodNs_ / 1e6;
        }
    }
    if (frames_ > 0) stats.visible = int64_t(args_[1]);

    uint32_t imageIndex = 0;
    VkResult acquire = vkAcquireNextImageKHR(device_, swapchain_, UINT64_MAX, acquired_, VK_NULL_HANDLE, &imageIndex);
    if (acquire == VK_ERROR_OUT_OF_DATE_KHR) {
        // The surface changed under the swapchain: remake it and try once more.
        if (!recreateSwapchain()) return fail(2, acquire, "vkAcquireNextImageKHR");
        acquire = vkAcquireNextImageKHR(device_, swapchain_, UINT64_MAX, acquired_, VK_NULL_HANDLE, &imageIndex);
    }
    if (acquire == VK_ERROR_OUT_OF_DATE_KHR) return fail(1, acquire, "vkAcquireNextImageKHR");
    if (acquire != VK_SUCCESS && acquire != VK_SUBOPTIMAL_KHR) return fail(2, acquire, "vkAcquireNextImageKHR");
    if (acquire == VK_SUBOPTIMAL_KHR) swapchainStale_ = true;  // draw this one, remake before the next
    vkResetFences(device_, 1, &fence_);

    // Camera: SHARP's look-at model; intrinsics scaled so the source image covers the
    // framebuffer (centre crop), times the zoom factor.
    PushConstants pc{};
    const float eye[3] = {eyeX, eyeY, eyeZ};
    lookAt(eye, header_.focus, pc.view);
    const VkExtent2D active = activeExtent();
    const float w = float(active.width), h = float(active.height);
    const float cover = std::max(w / float(header_.width), h / float(header_.height));
    const float f = header_.focalPx * cover * zoom;
    pc.intrinsics[0] = f;
    pc.intrinsics[1] = f;
    // Framing: source px (u - W/2 - offset) land at the screen centre (f / focalPx is
    // framebuffer px per source px).
    const float pxPerSource = f / header_.focalPx;
    pc.intrinsics[2] = 0.5f * w - frameOffset_[0] * pxPerSource;
    pc.intrinsics[3] = 0.5f * h - frameOffset_[1] * pxPerSource;
    pc.viewport[0] = w;
    pc.viewport[1] = h;
    pc.viewport[2] = 0.0f;  // eps2d: SHARP renders with no low-pass dilation
    pc.viewport[3] = float(header_.count);
    pc.debug[0] = float(debugMode_);
    pc.debug[1] = 1.0f / header_.covScale;
    pc.debug[2] = highlight_[0] > 0.0f ? highlight_[0] : 1.0f;
    pc.debug[3] = highlight_[1];
    pc.color[0] = displayP3_ ? 1.0f : 0.0f;
    pc.color[1] = highlightColor_[0];
    pc.color[2] = highlightColor_[1];
    pc.color[3] = highlightColor_[2];

    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkResetCommandBuffer(commandBuffer_, 0);
    vkBeginCommandBuffer(commandBuffer_, &begin);
    if (haveTimestamps_) {
        vkCmdResetQueryPool(commandBuffer_, queryPool_, 0, 3);
        vkCmdWriteTimestamp(commandBuffer_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, queryPool_, 0);
    }
    // Project every splat once, scan the per-workgroup visible counts, then compact the
    // visible ones in order; the draw reads only those, with its count from the scan.
    const uint32_t blocks = (header_.count + kProjectGroup - 1) / kProjectGroup;
    VkMemoryBarrier computeToCompute{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    computeToCompute.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    computeToCompute.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdBindDescriptorSets(commandBuffer_, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout_, 0, 1, &descriptorSet_,
                            0, nullptr);
    vkCmdPushConstants(commandBuffer_, pipelineLayout_, kPushStages, 0, sizeof(pc), &pc);
    vkCmdBindPipeline(commandBuffer_, VK_PIPELINE_BIND_POINT_COMPUTE, projectPipeline_);
    vkCmdDispatch(commandBuffer_, blocks, 1, 1);
    vkCmdPipelineBarrier(commandBuffer_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                         1, &computeToCompute, 0, nullptr, 0, nullptr);
    vkCmdBindPipeline(commandBuffer_, VK_PIPELINE_BIND_POINT_COMPUTE, scanPipeline_);
    vkCmdDispatch(commandBuffer_, 1, 1, 1);
    vkCmdPipelineBarrier(commandBuffer_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                         1, &computeToCompute, 0, nullptr, 0, nullptr);
    vkCmdBindPipeline(commandBuffer_, VK_PIPELINE_BIND_POINT_COMPUTE, compactPipeline_);
    vkCmdDispatch(commandBuffer_, blocks, 1, 1);
    VkMemoryBarrier computeToDraw{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    computeToDraw.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    computeToDraw.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
    vkCmdPipelineBarrier(commandBuffer_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT, 0, 1,
                         &computeToDraw, 0, nullptr, 0, nullptr);
    if (haveTimestamps_) {
        vkCmdWriteTimestamp(commandBuffer_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, queryPool_, 1);
    }
    VkClearValue clear{};
    clear.color = {{0.0f, 0.0f, 0.0f, 1.0f}};
    VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    rpbi.renderPass = renderPass_;
    rpbi.framebuffer = framebuffer_;
    rpbi.renderArea = {{0, 0}, active};
    rpbi.clearValueCount = 1;
    rpbi.pClearValues = &clear;
    vkCmdBeginRenderPass(commandBuffer_, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
    VkViewport vp{0.0f, 0.0f, w, h, 0.0f, 1.0f};
    VkRect2D scissor{{0, 0}, active};
    vkCmdSetViewport(commandBuffer_, 0, 1, &vp);
    vkCmdSetScissor(commandBuffer_, 0, 1, &scissor);
    vkCmdBindPipeline(commandBuffer_, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_);
    vkCmdBindDescriptorSets(commandBuffer_, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout_, 0, 1, &descriptorSet_,
                            0, nullptr);
    vkCmdDrawIndirect(commandBuffer_, argsBuffer_, 0, 1, 0);
    vkCmdEndRenderPass(commandBuffer_);

    // Upsample (bilinear) into the swapchain image; the sRGB format encodes on write.
    VkImageMemoryBarrier toDst{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    toDst.srcAccessMask = 0;
    toDst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    toDst.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    toDst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    toDst.srcQueueFamilyIndex = toDst.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toDst.image = images_[imageIndex];
    toDst.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(commandBuffer_, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr,
                         0, nullptr, 1, &toDst);
    VkImageBlit blit{};
    blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    blit.srcOffsets[1] = {int32_t(active.width), int32_t(active.height), 1};
    blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    blit.dstOffsets[1] = {int32_t(extent_.width), int32_t(extent_.height), 1};
    vkCmdBlitImage(commandBuffer_, offscreen_, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, images_[imageIndex],
                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);
    VkImageMemoryBarrier toPresent = toDst;
    toPresent.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    toPresent.dstAccessMask = 0;
    toPresent.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    toPresent.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    vkCmdPipelineBarrier(commandBuffer_, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0,
                         nullptr, 0, nullptr, 1, &toPresent);
    if (haveTimestamps_) {
        vkCmdWriteTimestamp(commandBuffer_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queryPool_, 2);
    }
    VkMemoryBarrier toHost{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    toHost.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    toHost.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(commandBuffer_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1,
                         &toHost, 0, nullptr, 0, nullptr);
    vkEndCommandBuffer(commandBuffer_);

    VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_TRANSFER_BIT;  // the blit writes the image
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.waitSemaphoreCount = 1;
    submit.pWaitSemaphores = &acquired_;
    submit.pWaitDstStageMask = &waitStage;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &commandBuffer_;
    submit.signalSemaphoreCount = 1;
    submit.pSignalSemaphores = &rendered_;
    VkResult submitted = vkQueueSubmit(queue_, 1, &submit, fence_);
    if (submitted != VK_SUCCESS) return fail(2, submitted, "vkQueueSubmit");

    VkPresentInfoKHR present{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    present.waitSemaphoreCount = 1;
    present.pWaitSemaphores = &rendered_;
    present.swapchainCount = 1;
    present.pSwapchains = &swapchain_;
    present.pImageIndices = &imageIndex;
    VkResult presented = vkQueuePresentKHR(queue_, &present);
    if (presented == VK_ERROR_OUT_OF_DATE_KHR || presented == VK_SUBOPTIMAL_KHR) {
        swapchainStale_ = true;
        if (presented == VK_ERROR_OUT_OF_DATE_KHR) return fail(1, presented, "vkQueuePresentKHR");
    } else if (presented != VK_SUCCESS) {
        return fail(2, presented, "vkQueuePresentKHR");
    }

    ++frames_;
    stats.cpuMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cpuStart).count();
    return stats;
}

void SplatRenderer::destroy() {
    if (!device_) {
        if (instance_) vkDestroyInstance(instance_, nullptr);
        instance_ = VK_NULL_HANDLE;
        if (window_) ANativeWindow_release(window_);
        window_ = nullptr;
        return;
    }
    vkDeviceWaitIdle(device_);
    destroySwapchain();
    if (swapchain_) vkDestroySwapchainKHR(device_, swapchain_, nullptr);
    if (pipeline_) vkDestroyPipeline(device_, pipeline_, nullptr);
    for (VkPipeline pl : {projectPipeline_, scanPipeline_, compactPipeline_}) {
        if (pl) vkDestroyPipeline(device_, pl, nullptr);
    }
    if (pipelineLayout_) vkDestroyPipelineLayout(device_, pipelineLayout_, nullptr);
    if (renderPass_) vkDestroyRenderPass(device_, renderPass_, nullptr);
    if (descriptorPool_) vkDestroyDescriptorPool(device_, descriptorPool_, nullptr);
    if (setLayout_) vkDestroyDescriptorSetLayout(device_, setLayout_, nullptr);
    if (splatBuffer_) vkDestroyBuffer(device_, splatBuffer_, nullptr);
    if (splatMemory_) vkFreeMemory(device_, splatMemory_, nullptr);
    if (projectedBuffer_) vkDestroyBuffer(device_, projectedBuffer_, nullptr);
    if (projectedMemory_) vkFreeMemory(device_, projectedMemory_, nullptr);
    for (VkBuffer b : {blockBuffer_, argsBuffer_, compactBuffer_}) {
        if (b) vkDestroyBuffer(device_, b, nullptr);
    }
    for (VkDeviceMemory m : {blockMemory_, argsMemory_, compactMemory_}) {
        if (m) vkFreeMemory(device_, m, nullptr);
    }
    if (queryPool_) vkDestroyQueryPool(device_, queryPool_, nullptr);
    if (acquired_) vkDestroySemaphore(device_, acquired_, nullptr);
    if (rendered_) vkDestroySemaphore(device_, rendered_, nullptr);
    if (fence_) vkDestroyFence(device_, fence_, nullptr);
    if (commandPool_) vkDestroyCommandPool(device_, commandPool_, nullptr);
    vkDestroyDevice(device_, nullptr);
    if (surface_) vkDestroySurfaceKHR(instance_, surface_, nullptr);
    vkDestroyInstance(instance_, nullptr);
    if (window_) ANativeWindow_release(window_);
    *this = SplatRenderer();
}

}  // namespace spatial
