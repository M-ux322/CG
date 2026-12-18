#include "application.hpp"

#include <imgui.h>
#include <array>
#include <vector>
#include <cstdint>

#include <cstring>
#include <fstream>
#include <stdexcept>
#include <cstddef>
#include <string>
#include <cmath>
#include <array>
#include <algorithm>
#include <iostream>
#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

namespace application {

float rotationAngle = 0.0f;

float rotationSpeed = 0.7f;
bool autoRotate = true;

float objectScale = 0.38f;

float positionX = 0.0f;
float positionY = 0.0f;
float positionZ = 0.0f;

float manualRotationX = 0.0f;
float manualRotationY = 0.0f;
float manualRotationZ = 0.0f;

float stretchX = 1.0f;
float stretchY = 1.0f;
float stretchZ = 1.0f;

bool trajectoryEnabled = true;

float trajectoryTime = 0.0f;
float trajectorySpeed = 0.7f;
float trajectoryRadius = 0.35f;
float trajectoryHeight = 0.3f;

float figureColor[3] = {1.0f, 1.0f, 1.0f};

using Matrix4 = std::array<float, 16>;

bool perspectiveProjection = true;
float cameraPosition[3] = {0.0f, 0.0f, 4.0f};
float cameraRotation[2] = {0.0f, 0.0f};
float cameraFov = 45.0f;
float lightDirection[3] = {-0.5f, -1.0f, -0.7f};
float lightColor[3] = {1.0f, 1.0f, 1.0f};
float lightIntensity = 1.5f;
float ambientColor[3] = {0.18f, 0.18f, 0.18f};
float materialAlbedo[3] = {1.0f, 1.0f, 1.0f};
float materialSpecular[3] = {1.0f, 1.0f, 1.0f};
float materialShininess = 32.0f;
constexpr uint32_t SHADOW_SIZE = 2048;
float shadowArea = 7.0f;
float shadowBias = 1.5f;
float shadowSlopeBias = 1.75f;
bool sunShadows = true;
bool spotShadows = true;



struct Vertex {
    float position[3];
    float color[3];
    float normal[3];
    float uv[2];
};

std::vector<Vertex> vertices;
std::vector<uint32_t> indices;

VkBuffer vertexBuffer = VK_NULL_HANDLE;
VmaAllocation vertexAllocation = VK_NULL_HANDLE;

VkBuffer indexBuffer = VK_NULL_HANDLE;
VmaAllocation indexAllocation = VK_NULL_HANDLE;

VkPipeline graphicsPipeline = VK_NULL_HANDLE;
VkPipeline shadowPipeline = VK_NULL_HANDLE;
VkImage shadowImages[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
VmaAllocation shadowAllocations[2] = {};
VkImageView shadowViews[2] = {};
VkSampler shadowSampler = VK_NULL_HANDLE;
VkFormat shadowFormat = VK_FORMAT_D32_SFLOAT;
uint32_t objectFirstIndex[3] = {};
uint32_t objectIndexCount[3] = {};

VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;

VkPipeline lightGizmoTrianglePipeline = VK_NULL_HANDLE;
VkPipeline lightGizmoLinePipeline = VK_NULL_HANDLE;

VkBuffer lightGizmoVertexBuffer = VK_NULL_HANDLE;
VmaAllocation lightGizmoVertexAllocation = VK_NULL_HANDLE;

VkBuffer lightGizmoIndexBuffer = VK_NULL_HANDLE;
VmaAllocation lightGizmoIndexAllocation = VK_NULL_HANDLE;

uint32_t lightGizmoTriangleIndexCount = 0;
uint32_t lightGizmoLineIndexCount = 0;

struct alignas(16) SceneUniform {
    Matrix4 viewProjection;
    Matrix4 shadowVP[2];
    float cameraPosition[4];
    float lightDirection[4];
    float lightColorIntensity[4];
    float ambient[4];
};

struct alignas(16) ObjectUniform {
    Matrix4 model;
    float tint[4];
    float albedo[4];
    float specular[4];
};
VkDescriptorSetLayout sceneDescriptorLayout = VK_NULL_HANDLE;
VkDescriptorSetLayout objectDescriptorLayout = VK_NULL_HANDLE;
VkDescriptorPool objectDescriptorPool = VK_NULL_HANDLE;
VkDescriptorSet sceneDescriptorSet = VK_NULL_HANDLE;
VkDescriptorSet materialDescriptorSets[3] = {};
VkDeviceSize objectStride = 0;
int selectedMaterial[2] = {0, 1};
bool effectEnabled[2] = {true, false};
float effectStrength = 0.09f;
float effectSpeed = 1.0f;
float elapsedTime = 0.0f;
struct Texture { VkImage image = VK_NULL_HANDLE; VmaAllocation allocation = VK_NULL_HANDLE; VkImageView view = VK_NULL_HANDLE; };
struct Material { Texture albedo, specular, emissive; };
Material materials[3];
VkSampler textureSampler = VK_NULL_HANDLE;
VkCommandPool transferPool = VK_NULL_HANDLE;
VkBuffer sceneUniformBuffer = VK_NULL_HANDLE;
VmaAllocation sceneUniformAllocation = VK_NULL_HANDLE;

struct PointLightUI {
    float position[3] = {0.0f, 0.0f, 1.0f};
    float color[3] = {1.0f, 0.9f, 0.7f};
    float intensity = 2.0f;
};
constexpr uint32_t MAX_POINT_LIGHTS = 32;
std::vector<PointLightUI> pointLights = {PointLightUI{}};
struct alignas(16) PointLightsGPU {
    uint32_t count = 0;
    uint32_t padding[3] = {};
    float values[MAX_POINT_LIGHTS][8] = {};
};

struct SpotLightUI {
    float position[3] = {0.0f, 2.0f, 0.0f};
    float direction[3] = {0.0f, -1.0f, 0.0f};
    float color[3] = {1.0f, 0.95f, 0.75f};
    float intensity = 5.0f;
    float innerAngle = 18.0f;
    float outerAngle = 28.0f;
};
constexpr uint32_t MAX_SPOT_LIGHTS = 16;
std::vector<SpotLightUI> spotLights = {SpotLightUI{}};
bool showLightGizmos = true;
struct alignas(16) SpotLightsGPU {
    uint32_t count = 0;
    uint32_t padding[3] = {};
    float values[MAX_SPOT_LIGHTS][12] = {};
};

VkBuffer pointLightsBuffer = VK_NULL_HANDLE;
VmaAllocation pointLightsAllocation = VK_NULL_HANDLE;
VkBuffer spotLightsBuffer = VK_NULL_HANDLE;
VmaAllocation spotLightsAllocation = VK_NULL_HANDLE;
VkBuffer objectUniformBuffer = VK_NULL_HANDLE;
VmaAllocation objectUniformAllocation = VK_NULL_HANDLE;


std::array<float, 3> proceduralColor(
    const std::array<float, 3>& position
) {
    return {
        (position[0] + 1.0f) * 0.5f,
        (position[1] + 1.0f) * 0.5f,
        (position[2] + 1.0f) * 0.5f
    };
}


void createTruncatedTetrahedron() {
    vertices.clear();
    indices.clear();

    const std::array<std::array<float, 3>, 4> original = {{
        {{ 1.0f,  1.0f,  1.0f}},
        {{ 1.0f, -1.0f, -1.0f}},
        {{-1.0f,  1.0f, -1.0f}},
        {{-1.0f, -1.0f,  1.0f}}
    }};

    // 12 точек на рёбрах исходного тетраэдра.
    std::array<std::array<float, 3>, 12> points{};
    int pointIndex[4][4] = {};

    int nextIndex = 0;

    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            if (i == j) {
                continue;
            }

            pointIndex[i][j] = nextIndex;

            for (int k = 0; k < 3; ++k) {
                points[nextIndex][k] =
                    (2.0f * original[i][k] +
                     original[j][k]) / 3.0f;
            }

            ++nextIndex;
        }
    }

    auto addFace = [&](const std::vector<int>& face) {

        const auto& p0 = points[face[0]];
        const auto& p1 = points[face[1]];
        const auto& p2 = points[face[2]];

        const float ux = p1[0] - p0[0];
        const float uy = p1[1] - p0[1];
        const float uz = p1[2] - p0[2];

        const float vx = p2[0] - p0[0];
        const float vy = p2[1] - p0[1];
        const float vz = p2[2] - p0[2];

        float nx = uy * vz - uz * vy;
        float ny = uz * vx - ux * vz;
        float nz = ux * vy - uy * vx;

        const float length = std::sqrt(nx * nx + ny * ny + nz * nz);

        if (length > 0.000001f) {
            nx /= length;
            ny /= length;
            nz /= length;
        }

        // Разворачиваем нормаль наружу от центра тетраэдра.
        const float centerX = (p0[0] + p1[0] + p2[0]) / 3.0f;
        const float centerY = (p0[1] + p1[1] + p2[1]) / 3.0f;
        const float centerZ = (p0[2] + p1[2] + p2[2]) / 3.0f;

        if (nx * centerX + ny * centerY + nz * centerZ < 0.0f) {
            nx = -nx;
            ny = -ny;
            nz = -nz;
        }
        const uint32_t start =
            static_cast<uint32_t>(vertices.size());

        for (size_t faceIndex = 0; faceIndex < face.size(); ++faceIndex) {
            int point = face[faceIndex];
            Vertex vertex{};

            for (int k = 0; k < 3; ++k) {
                vertex.position[k] = points[point][k];
                vertex.color[k] = (points[point][k] + 1.0f) * 0.5f;
            }

            vertex.normal[0] = nx;
            vertex.normal[1] = ny;
            vertex.normal[2] = nz;
            // Radial UV mapping, independently for each polygon.
            const float angle = 6.28318530718f * float(faceIndex) / float(face.size());
            vertex.uv[0] = 0.5f + 0.47f * std::cos(angle);
            vertex.uv[1] = 0.5f + 0.47f * std::sin(angle);
            vertices.push_back(vertex);
        }

        for (uint32_t k = 1;
             k + 1 < static_cast<uint32_t>(face.size());
             ++k) {
            indices.push_back(start);
            indices.push_back(start + k);
            indices.push_back(start + k + 1);
        }
    };

    for (int i = 0; i < 4; ++i) {
        std::vector<int> face;

        for (int j = 0; j < 4; ++j) {
            if (i != j) {
                face.push_back(pointIndex[i][j]);
            }
        }

        addFace(face);
    }

    const int originalFaces[4][3] = {
        {0, 1, 2},
        {0, 3, 1},
        {0, 2, 3},
        {1, 3, 2}
    };

    for (int f = 0; f < 4; ++f) {
        const int a = originalFaces[f][0];
        const int b = originalFaces[f][1];
        const int c = originalFaces[f][2];

        addFace({
            pointIndex[a][b],
            pointIndex[b][a],
            pointIndex[b][c],
            pointIndex[c][b],
            pointIndex[c][a],
            pointIndex[a][c]
        });
    }
    objectFirstIndex[0] = 0;
    objectIndexCount[0] = static_cast<uint32_t>(indices.size());
    objectFirstIndex[1] = 0;
    objectIndexCount[1] = objectIndexCount[0];
    objectFirstIndex[2] = static_cast<uint32_t>(indices.size());
    // Floor in XZ plane, facing +Y.  Two triangles, stone material.
    const uint32_t start = static_cast<uint32_t>(vertices.size());
    const float coords[4][3] = {{-4,-0.85f,-4},{-4,-0.85f,4},{4,-0.85f,4},{4,-0.85f,-4}};
    for (int i=0;i<4;++i) {
        Vertex v{};
        for(int j=0;j<3;++j) { v.position[j]=coords[i][j]; v.color[j]=0.8f; }
        v.normal[1]=1.0f;
        v.uv[0]=(i>=2)?4.0f:0.0f;
        v.uv[1]=(i==1 || i==2)?4.0f:0.0f;
        vertices.push_back(v);
    }
    indices.insert(indices.end(),{start,start+1,start+2,start,start+2,start+3});
    objectIndexCount[2] = 6;
}

bool createBuffer(
    VkDeviceSize size,
    VkBufferUsageFlags usage,
    const void* data,
    VkBuffer& buffer,
    VmaAllocation& allocation
) {
    auto& context = graphics::internal::context;

    VkBufferCreateInfo bufferInfo{};
    bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bufferInfo.size = size;
    bufferInfo.usage = usage;
    bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo allocationInfo{};
    allocationInfo.usage = VMA_MEMORY_USAGE_AUTO;
    allocationInfo.flags =
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;

    if (vmaCreateBuffer(
            context.allocator,
            &bufferInfo,
            &allocationInfo,
            &buffer,
            &allocation,
            nullptr
        ) != VK_SUCCESS) {
        return false;
    }

    void* mappedData = nullptr;

    if (vmaMapMemory(
            context.allocator,
            allocation,
            &mappedData
        ) != VK_SUCCESS) {
        vmaDestroyBuffer(context.allocator, buffer, allocation);
        buffer = VK_NULL_HANDLE;
        allocation = VK_NULL_HANDLE;
        return false;
    }

    std::memcpy(mappedData, data, static_cast<size_t>(size));
    vmaFlushAllocation(context.allocator, allocation, 0, size);
    vmaUnmapMemory(context.allocator, allocation);

    return true;
}

VkCommandBuffer beginTransfer() {
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = transferPool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    if (vkAllocateCommandBuffers(graphics::internal::context.device, &ai, &cb) != VK_SUCCESS)
        throw std::runtime_error("transfer command allocation failed");
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cb, &bi);
    return cb;
}
void endTransfer(VkCommandBuffer cb) {
    auto& c = graphics::internal::context;
    vkEndCommandBuffer(cb);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    if (vkQueueSubmit(c.graphics_queue, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS)
        throw std::runtime_error("transfer submit failed");
    vkQueueWaitIdle(c.graphics_queue);
    vkFreeCommandBuffers(c.device, transferPool, 1, &cb);
}
bool uploadDeviceBuffer(VkDeviceSize size, VkBufferUsageFlags usage, const void* src,
                        VkBuffer& target, VmaAllocation& allocation) {
    auto& c = graphics::internal::context;
    VkBuffer staging = VK_NULL_HANDLE;
    VmaAllocation stagingAlloc = VK_NULL_HANDLE;
    if (!createBuffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, src, staging, stagingAlloc)) return false;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = size;
    bi.usage = usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VmaAllocationCreateInfo ai{};
    ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    ai.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    if (vmaCreateBuffer(c.allocator, &bi, &ai, &target, &allocation, nullptr) != VK_SUCCESS) {
        vmaDestroyBuffer(c.allocator, staging, stagingAlloc); return false;
    }
    auto cb = beginTransfer();
    VkBufferCopy copy{0, 0, size};
    vkCmdCopyBuffer(cb, staging, target, 1, &copy);
    endTransfer(cb);
    vmaDestroyBuffer(c.allocator, staging, stagingAlloc);
    return true;
}
void imageBarrier(VkCommandBuffer cb, VkImage image, VkImageLayout oldLayout,
                  VkImageLayout newLayout, VkAccessFlags srcAccess, VkAccessFlags dstAccess,
                  VkPipelineStageFlags srcStage, VkPipelineStageFlags dstStage) {
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.oldLayout = oldLayout; b.newLayout = newLayout;
    b.srcAccessMask = srcAccess; b.dstAccessMask = dstAccess;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = image;
    b.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    b.subresourceRange.levelCount = 1;
    b.subresourceRange.layerCount = 1;
    vkCmdPipelineBarrier(cb, srcStage, dstStage, 0, 0, nullptr, 0, nullptr, 1, &b);
}
bool loadTexture(const char* filename, Texture& texture) {
    auto& c = graphics::internal::context;
    int w=0,h=0,channels=0;
    stbi_uc* pixels = stbi_load(filename, &w, &h, &channels, STBI_rgb_alpha);
    if (!pixels || w <= 0 || h <= 0) {
        std::cerr << "Cannot load texture " << filename << ": " << stbi_failure_reason() << '\n';
        if (pixels) stbi_image_free(pixels);
        return false;
    }
    VkDeviceSize size = VkDeviceSize(w) * VkDeviceSize(h) * 4;
    VkBuffer staging = VK_NULL_HANDLE;
    VmaAllocation stagingAlloc = VK_NULL_HANDLE;
    bool ok = createBuffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, pixels, staging, stagingAlloc);
    stbi_image_free(pixels);
    if (!ok) return false;
    VkImageCreateInfo ii{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = VK_FORMAT_R8G8B8A8_UNORM;
    ii.extent = {uint32_t(w),uint32_t(h),1};
    ii.mipLevels = 1; ii.arrayLayers = 1; ii.samples = VK_SAMPLE_COUNT_1_BIT;
    ii.tiling = VK_IMAGE_TILING_OPTIMAL;
    ii.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VmaAllocationCreateInfo ai{};
    ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    ai.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    if (vmaCreateImage(c.allocator, &ii, &ai, &texture.image, &texture.allocation, nullptr) != VK_SUCCESS) {
        vmaDestroyBuffer(c.allocator, staging, stagingAlloc); return false;
    }
    VkCommandBuffer cb = beginTransfer();
    imageBarrier(cb, texture.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                 0, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    VkBufferImageCopy region{};
    region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    region.imageSubresource.layerCount = 1;
    region.imageExtent = {uint32_t(w),uint32_t(h),1};
    vkCmdCopyBufferToImage(cb, staging, texture.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    imageBarrier(cb, texture.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                 VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                 VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
    endTransfer(cb);
    vmaDestroyBuffer(c.allocator, staging, stagingAlloc);
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = texture.image; vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = VK_FORMAT_R8G8B8A8_UNORM;
    vi.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    vi.subresourceRange.levelCount = 1; vi.subresourceRange.layerCount = 1;
    return vkCreateImageView(c.device, &vi, nullptr, &texture.view) == VK_SUCCESS;
}
bool createTextures() {
    auto& c = graphics::internal::context;
    VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pi.queueFamilyIndex = c.graphics_queue_index;
    pi.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    if (vkCreateCommandPool(c.device, &pi, nullptr, &transferPool) != VK_SUCCESS) return false;
    const char* files[3][3] = {
        {"textures/metal_albedo.png", "textures/metal_specular.png", "textures/black.png"},
        {"textures/lava_albedo.png", "textures/lava_specular.png", "textures/lava_emissive.png"},
        {"textures/stone_albedo.png", "textures/black.png", "textures/black.png"}
    };
    for (int i=0; i<3; ++i)
        if (!loadTexture(files[i][0],materials[i].albedo) ||
            !loadTexture(files[i][1],materials[i].specular) ||
            !loadTexture(files[i][2],materials[i].emissive)) return false;
    VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    si.magFilter = VK_FILTER_LINEAR; si.minFilter = VK_FILTER_LINEAR;
    si.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    si.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    si.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    si.maxLod = 0.0f;
    return vkCreateSampler(c.device, &si, nullptr, &textureSampler) == VK_SUCCESS;
}

bool createGeometryBuffers() {
    const VkDeviceSize vertexSize =
        sizeof(Vertex) * vertices.size();

    const VkDeviceSize indexSize =
        sizeof(uint32_t) * indices.size();

    if (!uploadDeviceBuffer(
            vertexSize,
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
            vertices.data(),
            vertexBuffer,
            vertexAllocation
        )) {
        return false;
    }

    if (!uploadDeviceBuffer(
            indexSize,
            VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
            indices.data(),
            indexBuffer,
            indexAllocation
        )) {
        auto& context = graphics::internal::context;

        vmaDestroyBuffer(
            context.allocator,
            vertexBuffer,
            vertexAllocation
        );

        vertexBuffer = VK_NULL_HANDLE;
        vertexAllocation = VK_NULL_HANDLE;

        return false;
    }

    return true;
}


std::vector<char> readShaderFile(const char* filename) {
    std::ifstream file(filename, std::ios::ate | std::ios::binary);

    if (!file.is_open()) {
        throw std::runtime_error(
            std::string("Cannot open shader: ") + filename
        );
    }

    const size_t fileSize =
        static_cast<size_t>(file.tellg());

    std::vector<char> buffer(fileSize);

    file.seekg(0);
    file.read(buffer.data(), fileSize);

    return buffer;
}

VkShaderModule createShaderModule(
    const std::vector<char>& code
) {
    auto& context = graphics::internal::context;

    VkShaderModuleCreateInfo createInfo{};
    createInfo.sType =
        VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;

    createInfo.codeSize = code.size();
    createInfo.pCode =
        reinterpret_cast<const uint32_t*>(code.data());

    VkShaderModule shaderModule = VK_NULL_HANDLE;

    if (vkCreateShaderModule(
            context.device,
            &createInfo,
            nullptr,
            &shaderModule
        ) != VK_SUCCESS) {
        throw std::runtime_error(
            "Failed to create shader module"
        );
    }

    return shaderModule;
}

bool createShadowResources() {
    auto& c = graphics::internal::context;
    VkFormatProperties props{};
    vkGetPhysicalDeviceFormatProperties(c.physical_device, shadowFormat, &props);
    const VkFormatFeatureFlags required = VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
    if ((props.optimalTilingFeatures & required) != required) return false;
    for (int i=0;i<2;++i) {
        VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        info.imageType=VK_IMAGE_TYPE_2D; info.format=shadowFormat;
        info.extent={SHADOW_SIZE,SHADOW_SIZE,1};
        info.mipLevels=1; info.arrayLayers=1; info.samples=VK_SAMPLE_COUNT_1_BIT;
        info.tiling=VK_IMAGE_TILING_OPTIMAL;
        info.usage=VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        info.sharingMode=VK_SHARING_MODE_EXCLUSIVE;
        VmaAllocationCreateInfo alloc{};
        alloc.usage=VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        if(vmaCreateImage(c.allocator,&info,&alloc,&shadowImages[i],&shadowAllocations[i],nullptr)!=VK_SUCCESS) return false;
        VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        view.image=shadowImages[i]; view.viewType=VK_IMAGE_VIEW_TYPE_2D; view.format=shadowFormat;
        view.subresourceRange.aspectMask=VK_IMAGE_ASPECT_DEPTH_BIT;
        view.subresourceRange.levelCount=1; view.subresourceRange.layerCount=1;
        if(vkCreateImageView(c.device,&view,nullptr,&shadowViews[i])!=VK_SUCCESS) return false;
    }
    VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    si.magFilter=VK_FILTER_LINEAR; si.minFilter=VK_FILTER_LINEAR;
    si.addressModeU=si.addressModeV=si.addressModeW=VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    si.borderColor=VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
    si.compareEnable=VK_TRUE;
    si.compareOp=VK_COMPARE_OP_LESS;
    si.minLod=0.0f; si.maxLod=0.0f;
    return vkCreateSampler(c.device,&si,nullptr,&shadowSampler)==VK_SUCCESS;
}

bool createObjectDescriptors() {
    auto& c = graphics::internal::context;
    VkDescriptorSetLayoutBinding sceneBindings[5]{};
    for (uint32_t i=0;i<5;++i) {
        sceneBindings[i].binding=i;
        sceneBindings[i].descriptorType=(i==0 || i>=3)?(i>=3?VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER):VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        sceneBindings[i].descriptorCount=1;
        sceneBindings[i].stageFlags=VK_SHADER_STAGE_VERTEX_BIT|VK_SHADER_STAGE_FRAGMENT_BIT;
    }
    VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    li.bindingCount=5; li.pBindings=sceneBindings;
    if (vkCreateDescriptorSetLayout(c.device,&li,nullptr,&sceneDescriptorLayout)!=VK_SUCCESS) return false;
    VkDescriptorSetLayoutBinding objectBindings[4]{};
    for (uint32_t i=0;i<4;++i) {
        objectBindings[i].binding=i;
        objectBindings[i].descriptorCount=1;
        objectBindings[i].descriptorType=i==0?VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        objectBindings[i].stageFlags=VK_SHADER_STAGE_VERTEX_BIT|VK_SHADER_STAGE_FRAGMENT_BIT;
    }
    li.bindingCount=4; li.pBindings=objectBindings;
    if (vkCreateDescriptorSetLayout(c.device,&li,nullptr,&objectDescriptorLayout)!=VK_SUCCESS) return false;
    VkDescriptorPoolSize sizes[4] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,1},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,2},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,3},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,11}
    };
    VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pi.maxSets=4; pi.poolSizeCount=4; pi.pPoolSizes=sizes;
    if (vkCreateDescriptorPool(c.device,&pi,nullptr,&objectDescriptorPool)!=VK_SUCCESS) return false;
    VkDescriptorSetLayout layouts[4]={sceneDescriptorLayout,objectDescriptorLayout,objectDescriptorLayout,objectDescriptorLayout};
    VkDescriptorSet sets[4]{};
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool=objectDescriptorPool; ai.descriptorSetCount=4; ai.pSetLayouts=layouts;
    if (vkAllocateDescriptorSets(c.device,&ai,sets)!=VK_SUCCESS) return false;
    sceneDescriptorSet=sets[0];
    for(int i=0;i<3;++i) materialDescriptorSets[i]=sets[i+1];
    SceneUniform scene{};
    if (!createBuffer(sizeof(scene),VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,&scene,sceneUniformBuffer,sceneUniformAllocation)) return false;
    PointLightsGPU points{}; SpotLightsGPU spots{};
    if (!createBuffer(sizeof(points),VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,&points,pointLightsBuffer,pointLightsAllocation)) return false;
    if (!createBuffer(sizeof(spots),VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,&spots,spotLightsBuffer,spotLightsAllocation)) return false;
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(c.physical_device,&props);
    VkDeviceSize alignment=props.limits.minUniformBufferOffsetAlignment;
    objectStride=(sizeof(ObjectUniform)+alignment-1)/alignment*alignment;
    std::vector<uint8_t> initial(size_t(objectStride*3),0);
    if (!createBuffer(objectStride*3,VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,initial.data(),objectUniformBuffer,objectUniformAllocation)) return false;
    VkDescriptorBufferInfo sceneInfos[3] = {
        {sceneUniformBuffer,0,sizeof(SceneUniform)},
        {pointLightsBuffer,0,sizeof(PointLightsGPU)},
        {spotLightsBuffer,0,sizeof(SpotLightsGPU)}
    };
    VkWriteDescriptorSet sceneWrites[3]{};
    for(int i=0;i<3;++i) {
        sceneWrites[i].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        sceneWrites[i].dstSet=sceneDescriptorSet;
        sceneWrites[i].dstBinding=i;
        sceneWrites[i].descriptorType=sceneBindings[i].descriptorType;
        sceneWrites[i].descriptorCount=1;
        sceneWrites[i].pBufferInfo=&sceneInfos[i];
    }
    vkUpdateDescriptorSets(c.device,3,sceneWrites,0,nullptr);
    VkDescriptorImageInfo shadowInfos[2]{};
    VkWriteDescriptorSet shadowWrites[2]{};
    for (int i=0;i<2;++i) {
        shadowInfos[i].sampler=shadowSampler;
        shadowInfos[i].imageView=shadowViews[i];
        shadowInfos[i].imageLayout=VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
        shadowWrites[i].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        shadowWrites[i].dstSet=sceneDescriptorSet;
        shadowWrites[i].dstBinding=3+i;
        shadowWrites[i].descriptorType=VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        shadowWrites[i].descriptorCount=1;
        shadowWrites[i].pImageInfo=&shadowInfos[i];
    }
    vkUpdateDescriptorSets(c.device,2,shadowWrites,0,nullptr);
    for(int i=0;i<3;++i) {
        VkDescriptorBufferInfo objectInfo{objectUniformBuffer,0,sizeof(ObjectUniform)};
        VkDescriptorImageInfo images[3]{};
        Texture* tex[3]={&materials[i].albedo,&materials[i].specular,&materials[i].emissive};
        for(int j=0;j<3;++j) {
            images[j].sampler=textureSampler;
            images[j].imageView=tex[j]->view;
            images[j].imageLayout=VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        }
        VkWriteDescriptorSet writes[4]{};
        for(int j=0;j<4;++j) {
            writes[j].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[j].dstSet=materialDescriptorSets[i];
            writes[j].dstBinding=j;
            writes[j].descriptorCount=1;
            writes[j].descriptorType=objectBindings[j].descriptorType;
            if(j==0) writes[j].pBufferInfo=&objectInfo;
            else writes[j].pImageInfo=&images[j-1];
        }
        vkUpdateDescriptorSets(c.device,4,writes,0,nullptr);
    }
    return true;
}

bool createGraphicsPipeline() {
    auto& context = graphics::internal::context;

    const auto vertCode =
        readShaderFile("shaders/tetrahedron.vert.spv");

    const auto fragCode =
        readShaderFile("shaders/tetrahedron.frag.spv");

    VkShaderModule vertModule =
        createShaderModule(vertCode);

    VkShaderModule fragModule =
        createShaderModule(fragCode);

    VkPipelineShaderStageCreateInfo vertStage{};
    vertStage.sType =
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    vertStage.stage = VK_SHADER_STAGE_VERTEX_BIT;
    vertStage.module = vertModule;
    vertStage.pName = "main";

    VkPipelineShaderStageCreateInfo fragStage{};
    fragStage.sType =
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    fragStage.stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    fragStage.module = fragModule;
    fragStage.pName = "main";

    VkPipelineShaderStageCreateInfo shaderStages[] = {
        vertStage, fragStage
    };

    VkVertexInputBindingDescription binding{};
    binding.binding = 0;
    binding.stride = sizeof(Vertex);
    binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

    VkVertexInputAttributeDescription attributes[4]{};

    attributes[0].binding = 0;
    attributes[0].location = 0;
    attributes[0].format = VK_FORMAT_R32G32B32_SFLOAT;
    attributes[0].offset = offsetof(Vertex, position);

    attributes[1].binding = 0;
    attributes[1].location = 1;
    attributes[1].format = VK_FORMAT_R32G32B32_SFLOAT;
    attributes[1].offset = offsetof(Vertex, color);

    attributes[2].binding = 0;
    attributes[2].location = 2;
    attributes[2].format = VK_FORMAT_R32G32B32_SFLOAT;
    attributes[2].offset = offsetof(Vertex, normal);

    attributes[3].binding = 0;
    attributes[3].location = 3;
    attributes[3].format = VK_FORMAT_R32G32_SFLOAT;
    attributes[3].offset = offsetof(Vertex, uv);

    VkPipelineVertexInputStateCreateInfo vertexInput{};
    vertexInput.sType =
        VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vertexInput.vertexBindingDescriptionCount = 1;
    vertexInput.pVertexBindingDescriptions = &binding;
    vertexInput.vertexAttributeDescriptionCount = 4;
    vertexInput.pVertexAttributeDescriptions = attributes;

    VkPipelineInputAssemblyStateCreateInfo inputAssembly{};
    inputAssembly.sType =
        VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    inputAssembly.topology =
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo viewportState{};
    viewportState.sType =
        VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    viewportState.viewportCount = 1;
    viewportState.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo rasterizer{};
    rasterizer.sType =
        VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rasterizer.polygonMode = VK_POLYGON_MODE_FILL;
    rasterizer.lineWidth = 1.0f;
    rasterizer.cullMode = VK_CULL_MODE_NONE;
    rasterizer.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;

    VkPipelineMultisampleStateCreateInfo multisampling{};
    multisampling.sType =
        VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    multisampling.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineColorBlendAttachmentState colorAttachment{};
    colorAttachment.colorWriteMask =
        VK_COLOR_COMPONENT_R_BIT |
        VK_COLOR_COMPONENT_G_BIT |
        VK_COLOR_COMPONENT_B_BIT |
        VK_COLOR_COMPONENT_A_BIT;

    VkPipelineColorBlendStateCreateInfo colorBlending{};
    colorBlending.sType =
        VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    colorBlending.attachmentCount = 1;
    colorBlending.pAttachments = &colorAttachment;

    VkPipelineDepthStencilStateCreateInfo depthStencil{};
    depthStencil.sType =
        VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    depthStencil.depthTestEnable = VK_TRUE;
    depthStencil.depthWriteEnable = VK_TRUE;
    depthStencil.depthCompareOp = VK_COMPARE_OP_LESS;

    VkDynamicState dynamicStates[] = {
        VK_DYNAMIC_STATE_VIEWPORT,
        VK_DYNAMIC_STATE_SCISSOR
    };

    VkPipelineDynamicStateCreateInfo dynamicState{};
    dynamicState.sType =
        VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dynamicState.dynamicStateCount = 2;
    dynamicState.pDynamicStates = dynamicStates;

	VkPushConstantRange pushConstant{};
	pushConstant.stageFlags =
		VK_SHADER_STAGE_VERTEX_BIT |
		VK_SHADER_STAGE_FRAGMENT_BIT;

	pushConstant.offset = 0;
	pushConstant.size = sizeof(Matrix4) + sizeof(float) * 4;

	VkPipelineLayoutCreateInfo layoutInfo{};
	layoutInfo.sType =
		VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
	layoutInfo.pushConstantRangeCount = 1;
	layoutInfo.pPushConstantRanges = &pushConstant;
    VkDescriptorSetLayout setLayouts[2] = {sceneDescriptorLayout, objectDescriptorLayout};
    layoutInfo.setLayoutCount = 2;
    layoutInfo.pSetLayouts = setLayouts;

    if (vkCreatePipelineLayout(
            context.device,
            &layoutInfo,
            nullptr,
            &pipelineLayout
        ) != VK_SUCCESS) {
        vkDestroyShaderModule(context.device, fragModule, nullptr);
        vkDestroyShaderModule(context.device, vertModule, nullptr);
        return false;
    }

    VkGraphicsPipelineCreateInfo pipelineInfo{};
    pipelineInfo.sType =
        VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    pipelineInfo.stageCount = 2;
    pipelineInfo.pStages = shaderStages;
    pipelineInfo.pVertexInputState = &vertexInput;
    pipelineInfo.pInputAssemblyState = &inputAssembly;
    pipelineInfo.pViewportState = &viewportState;
    pipelineInfo.pRasterizationState = &rasterizer;
    pipelineInfo.pMultisampleState = &multisampling;
    pipelineInfo.pDepthStencilState = &depthStencil;
    pipelineInfo.pColorBlendState = &colorBlending;
    pipelineInfo.pDynamicState = &dynamicState;
    pipelineInfo.layout = pipelineLayout;
    pipelineInfo.renderPass = context.render_pass;
    pipelineInfo.subpass = 0;

    const VkResult result = vkCreateGraphicsPipelines(
        context.device,
        VK_NULL_HANDLE,
        1,
        &pipelineInfo,
        nullptr,
        &graphicsPipeline
    );

    vkDestroyShaderModule(context.device, fragModule, nullptr);
    vkDestroyShaderModule(context.device, vertModule, nullptr);

    return result == VK_SUCCESS;
}

bool createShadowPipeline() {
    auto& context = graphics::internal::context;

    const auto vertCode =
        readShaderFile("shaders/shadow.vert.spv");


    VkShaderModule vertModule =
        createShaderModule(vertCode);


    VkPipelineShaderStageCreateInfo vertStage{};
    vertStage.sType =
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    vertStage.stage = VK_SHADER_STAGE_VERTEX_BIT;
    vertStage.module = vertModule;
    vertStage.pName = "main";

    VkPipelineShaderStageCreateInfo shaderStages[] = {vertStage};

    VkVertexInputBindingDescription binding{};
    binding.binding = 0;
    binding.stride = sizeof(Vertex);
    binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

    VkVertexInputAttributeDescription attributes[4]{};

    attributes[0].binding = 0;
    attributes[0].location = 0;
    attributes[0].format = VK_FORMAT_R32G32B32_SFLOAT;
    attributes[0].offset = offsetof(Vertex, position);

    attributes[1].binding = 0;
    attributes[1].location = 1;
    attributes[1].format = VK_FORMAT_R32G32B32_SFLOAT;
    attributes[1].offset = offsetof(Vertex, color);

    attributes[2].binding = 0;
    attributes[2].location = 2;
    attributes[2].format = VK_FORMAT_R32G32B32_SFLOAT;
    attributes[2].offset = offsetof(Vertex, normal);

    attributes[3].binding = 0;
    attributes[3].location = 3;
    attributes[3].format = VK_FORMAT_R32G32_SFLOAT;
    attributes[3].offset = offsetof(Vertex, uv);

    VkPipelineVertexInputStateCreateInfo vertexInput{};
    vertexInput.sType =
        VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vertexInput.vertexBindingDescriptionCount = 1;
    vertexInput.pVertexBindingDescriptions = &binding;
    vertexInput.vertexAttributeDescriptionCount = 1;
    vertexInput.pVertexAttributeDescriptions = attributes;

    VkPipelineInputAssemblyStateCreateInfo inputAssembly{};
    inputAssembly.sType =
        VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    inputAssembly.topology =
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo viewportState{};
    viewportState.sType =
        VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    viewportState.viewportCount = 1;
    viewportState.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo rasterizer{};
    rasterizer.sType =
        VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rasterizer.polygonMode = VK_POLYGON_MODE_FILL;
    rasterizer.lineWidth = 1.0f;
    rasterizer.cullMode = VK_CULL_MODE_NONE;
    rasterizer.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rasterizer.depthBiasEnable = VK_TRUE;

    VkPipelineMultisampleStateCreateInfo multisampling{};
    multisampling.sType =
        VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    multisampling.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineColorBlendAttachmentState colorAttachment{};
    colorAttachment.colorWriteMask =
        VK_COLOR_COMPONENT_R_BIT |
        VK_COLOR_COMPONENT_G_BIT |
        VK_COLOR_COMPONENT_B_BIT |
        VK_COLOR_COMPONENT_A_BIT;

    VkPipelineColorBlendStateCreateInfo colorBlending{};
    colorBlending.sType =
        VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    colorBlending.attachmentCount = 0;
    colorBlending.pAttachments = nullptr;

    VkPipelineDepthStencilStateCreateInfo depthStencil{};
    depthStencil.sType =
        VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    depthStencil.depthTestEnable = VK_TRUE;
    depthStencil.depthWriteEnable = VK_TRUE;
    depthStencil.depthCompareOp = VK_COMPARE_OP_LESS;

    VkDynamicState dynamicStates[] = {
        VK_DYNAMIC_STATE_VIEWPORT,
        VK_DYNAMIC_STATE_SCISSOR,
        VK_DYNAMIC_STATE_DEPTH_BIAS
    };

    VkPipelineDynamicStateCreateInfo dynamicState{};
    dynamicState.sType =
        VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dynamicState.dynamicStateCount = 3;
    dynamicState.pDynamicStates = dynamicStates;

    VkGraphicsPipelineCreateInfo pipelineInfo{};
    pipelineInfo.sType =
        VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    pipelineInfo.stageCount = 1;
    pipelineInfo.pStages = shaderStages;
    pipelineInfo.pVertexInputState = &vertexInput;
    pipelineInfo.pInputAssemblyState = &inputAssembly;
    pipelineInfo.pViewportState = &viewportState;
    pipelineInfo.pRasterizationState = &rasterizer;
    pipelineInfo.pMultisampleState = &multisampling;
    pipelineInfo.pDepthStencilState = &depthStencil;
    pipelineInfo.pColorBlendState = &colorBlending;
    pipelineInfo.pDynamicState = &dynamicState;
    pipelineInfo.layout = pipelineLayout;
    VkPipelineRenderingCreateInfo rendering{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    rendering.colorAttachmentCount = 0;
    rendering.depthAttachmentFormat = shadowFormat;
    pipelineInfo.pNext = &rendering;
    pipelineInfo.renderPass = VK_NULL_HANDLE;

    const VkResult result = vkCreateGraphicsPipelines(
        context.device,
        VK_NULL_HANDLE,
        1,
        &pipelineInfo,
        nullptr,
        &shadowPipeline
    );

    vkDestroyShaderModule(context.device, vertModule, nullptr);

    return result == VK_SUCCESS;
}

bool createLightGizmoGeometry() {
    std::vector<Vertex> gizmoVertices;
    std::vector<uint32_t> gizmoIndices;

    const float s = 0.08f;

    const float corners[8][3] = {
        {-s, -s, -s},
        { s, -s, -s},
        { s,  s, -s},
        {-s,  s, -s},
        {-s, -s,  s},
        { s, -s,  s},
        { s,  s,  s},
        {-s,  s,  s}
    };

    for (int i = 0; i < 8; ++i) {
        Vertex vertex{};

        for (int k = 0; k < 3; ++k) {
            vertex.position[k] = corners[i][k];
            vertex.color[k] = 1.0f;
            vertex.normal[k] = 0.0f;
        }

        gizmoVertices.push_back(vertex);
    }

    const uint32_t cubeIndices[] = {
        0, 2, 1, 0, 3, 2,
        4, 5, 6, 4, 6, 7,
        0, 1, 5, 0, 5, 4,
        2, 3, 7, 2, 7, 6,
        0, 4, 7, 0, 7, 3,
        1, 2, 6, 1, 6, 5
    };

    gizmoIndices.assign(
        std::begin(cubeIndices),
        std::end(cubeIndices)
    );

    lightGizmoTriangleIndexCount =
        static_cast<uint32_t>(gizmoIndices.size());

    if (!uploadDeviceBuffer(
            sizeof(Vertex) * gizmoVertices.size(),
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
            gizmoVertices.data(),
            lightGizmoVertexBuffer,
            lightGizmoVertexAllocation
        )) {
        return false;
    }

    if (!uploadDeviceBuffer(
            sizeof(uint32_t) * gizmoIndices.size(),
            VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
            gizmoIndices.data(),
            lightGizmoIndexBuffer,
            lightGizmoIndexAllocation
        )) {
        return false;
    }

    return true;
}

bool createLightGizmoPipeline() {
    auto& context = graphics::internal::context;

    const auto vertCode =
        readShaderFile("shaders/light_gizmo.vert.spv");

    const auto fragCode =
        readShaderFile("shaders/light_gizmo.frag.spv");

    VkShaderModule vertModule = createShaderModule(vertCode);
    VkShaderModule fragModule = createShaderModule(fragCode);

    VkPipelineShaderStageCreateInfo stages[2]{};

    stages[0].sType =
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vertModule;
    stages[0].pName = "main";

    stages[1].sType =
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fragModule;
    stages[1].pName = "main";

    VkVertexInputBindingDescription binding{};
    binding.binding = 0;
    binding.stride = sizeof(Vertex);
    binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

    VkVertexInputAttributeDescription attributes[3]{};

    attributes[0] = {
        0, 0, VK_FORMAT_R32G32B32_SFLOAT,
        static_cast<uint32_t>(offsetof(Vertex, position))
    };

    attributes[1] = {
        1, 0, VK_FORMAT_R32G32B32_SFLOAT,
        static_cast<uint32_t>(offsetof(Vertex, color))
    };

    attributes[2] = {
        2, 0, VK_FORMAT_R32G32B32_SFLOAT,
        static_cast<uint32_t>(offsetof(Vertex, normal))
    };

    VkPipelineVertexInputStateCreateInfo vertexInput{};
    vertexInput.sType =
        VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vertexInput.vertexBindingDescriptionCount = 1;
    vertexInput.pVertexBindingDescriptions = &binding;
    vertexInput.vertexAttributeDescriptionCount = 3;
    vertexInput.pVertexAttributeDescriptions = attributes;

    VkPipelineInputAssemblyStateCreateInfo assembly{};
    assembly.sType =
        VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo viewport{};
    viewport.sType =
        VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    viewport.viewportCount = 1;
    viewport.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo rasterizer{};
    rasterizer.sType =
        VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rasterizer.polygonMode = VK_POLYGON_MODE_FILL;
    rasterizer.cullMode = VK_CULL_MODE_NONE;
    rasterizer.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rasterizer.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo multisampling{};
    multisampling.sType =
        VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    multisampling.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineColorBlendAttachmentState attachment{};
    attachment.colorWriteMask =
        VK_COLOR_COMPONENT_R_BIT |
        VK_COLOR_COMPONENT_G_BIT |
        VK_COLOR_COMPONENT_B_BIT |
        VK_COLOR_COMPONENT_A_BIT;

    VkPipelineColorBlendStateCreateInfo blending{};
    blending.sType =
        VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    blending.attachmentCount = 1;
    blending.pAttachments = &attachment;

    VkPipelineDepthStencilStateCreateInfo depth{};
    depth.sType =
        VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    depth.depthTestEnable = VK_TRUE;
    depth.depthWriteEnable = VK_TRUE;
    depth.depthCompareOp = VK_COMPARE_OP_LESS;

    VkDynamicState dynamicStates[] = {
        VK_DYNAMIC_STATE_VIEWPORT,
        VK_DYNAMIC_STATE_SCISSOR
    };

    VkPipelineDynamicStateCreateInfo dynamic{};
    dynamic.sType =
        VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dynamic.dynamicStateCount = 2;
    dynamic.pDynamicStates = dynamicStates;

    VkGraphicsPipelineCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    info.stageCount = 2;
    info.pStages = stages;
    info.pVertexInputState = &vertexInput;
    info.pInputAssemblyState = &assembly;
    info.pViewportState = &viewport;
    info.pRasterizationState = &rasterizer;
    info.pMultisampleState = &multisampling;
    info.pColorBlendState = &blending;
    info.pDepthStencilState = &depth;
    info.pDynamicState = &dynamic;
    info.layout = pipelineLayout;
    info.renderPass = context.render_pass;
    info.subpass = 0;

    VkResult result = vkCreateGraphicsPipelines(
        context.device,
        VK_NULL_HANDLE,
        1,
        &info,
        nullptr,
        &lightGizmoTrianglePipeline
    );

    vkDestroyShaderModule(context.device, vertModule, nullptr);
    vkDestroyShaderModule(context.device, fragModule, nullptr);

    return result == VK_SUCCESS;
}

bool initialize() {
    if (!createTextures()) return false;
    createTruncatedTetrahedron();
    if (!createShadowResources()) return false;

    if (!createGeometryBuffers()) {
        return false;
    }

    if (!createObjectDescriptors()) {
        return false;
    }

    if (!createGraphicsPipeline()) {
        return false;
    }

    if (!createShadowPipeline()) return false;
    if (!createLightGizmoPipeline()) {
        return false;
    }

    if (!createLightGizmoGeometry()) {
        return false;
    }

    return true;
}

void shutdown() {
    auto& context = graphics::internal::context;

    vkQueueWaitIdle(context.graphics_queue);

    if (shadowPipeline) vkDestroyPipeline(context.device,shadowPipeline,nullptr);
    if (shadowSampler) vkDestroySampler(context.device,shadowSampler,nullptr);
    for(int i=0;i<2;++i) {
        if(shadowViews[i]) vkDestroyImageView(context.device,shadowViews[i],nullptr);
        if(shadowImages[i]) vmaDestroyImage(context.allocator,shadowImages[i],shadowAllocations[i]);
    }
    if (lightGizmoTrianglePipeline != VK_NULL_HANDLE) {
    vkDestroyPipeline(
        context.device,
        lightGizmoTrianglePipeline,
        nullptr
    );
    }

    if (lightGizmoLinePipeline != VK_NULL_HANDLE) {
        vkDestroyPipeline(
            context.device,
            lightGizmoLinePipeline,
            nullptr
        );
    }

    if (lightGizmoVertexBuffer != VK_NULL_HANDLE) {
        vmaDestroyBuffer(
            context.allocator,
            lightGizmoVertexBuffer,
            lightGizmoVertexAllocation
        );
    }

    if (lightGizmoIndexBuffer != VK_NULL_HANDLE) {
        vmaDestroyBuffer(
            context.allocator,
            lightGizmoIndexBuffer,
            lightGizmoIndexAllocation
        );
    }

	if (graphicsPipeline != VK_NULL_HANDLE) {
    vkDestroyPipeline(
        context.device,
        graphicsPipeline,
        nullptr
    );
    }

    if (pipelineLayout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(
            context.device,
            pipelineLayout,
            nullptr
        );
    }

    if (sceneUniformBuffer != VK_NULL_HANDLE)
        vmaDestroyBuffer(context.allocator, sceneUniformBuffer, sceneUniformAllocation);
    if (pointLightsBuffer != VK_NULL_HANDLE)
        vmaDestroyBuffer(context.allocator, pointLightsBuffer, pointLightsAllocation);
    if (spotLightsBuffer != VK_NULL_HANDLE)
        vmaDestroyBuffer(context.allocator, spotLightsBuffer, spotLightsAllocation);
    if (sceneDescriptorLayout != VK_NULL_HANDLE)
        vkDestroyDescriptorSetLayout(context.device, sceneDescriptorLayout, nullptr);
    if (objectUniformBuffer != VK_NULL_HANDLE)
        vmaDestroyBuffer(context.allocator, objectUniformBuffer, objectUniformAllocation);
    for (auto& material : materials) {
        Texture* tex[3] = {&material.albedo, &material.specular, &material.emissive};
        for (Texture* t : tex) {
            if (t->view) vkDestroyImageView(context.device, t->view, nullptr);
            if (t->image) vmaDestroyImage(context.allocator, t->image, t->allocation);
        }
    }
    if (textureSampler) vkDestroySampler(context.device, textureSampler, nullptr);
    if (transferPool) vkDestroyCommandPool(context.device, transferPool, nullptr);
    if (objectDescriptorPool != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(context.device, objectDescriptorPool, nullptr);
    }
    if (objectDescriptorLayout != VK_NULL_HANDLE) {
        vkDestroyDescriptorSetLayout(context.device, objectDescriptorLayout, nullptr);
    }

    if (indexBuffer != VK_NULL_HANDLE) {
        vmaDestroyBuffer(
            context.allocator,
            indexBuffer,
            indexAllocation
        );
    }

    if (vertexBuffer != VK_NULL_HANDLE) {
        vmaDestroyBuffer(
            context.allocator,
            vertexBuffer,
            vertexAllocation
        );
    }
}

void update(double time) {
    static double previousTime = time;

    double deltaTime = time - previousTime;
    previousTime = time;

    if (deltaTime < 0.0 || deltaTime > 0.1) {
        deltaTime = 0.0;
    }

    if (autoRotate) {
        rotationAngle +=
            rotationSpeed * static_cast<float>(deltaTime);
    }

	if (trajectoryEnabled) {
    trajectoryTime +=
        trajectorySpeed * static_cast<float>(deltaTime);
	}

    elapsedTime = static_cast<float>(time);
    ImGui::Begin("Lab 4 - Shadow Mapping");
    ImGui::SeparatorText("Shadow mapping");
    ImGui::Checkbox("Sun shadows", &sunShadows);
    ImGui::Checkbox("First spotlight shadows", &spotShadows);
    ImGui::SliderFloat("Orthographic coverage", &shadowArea, 3.0f, 20.0f);
    ImGui::SliderFloat("Depth bias", &shadowBias, 0.0f, 8.0f);
    ImGui::SliderFloat("Slope depth bias", &shadowSlopeBias, 0.0f, 8.0f);
    ImGui::SeparatorText("Textures and sampling");
    const char* names[] = {"Brushed metal", "Glowing lava", "Stone"};
    ImGui::Combo("Object 1 material", &selectedMaterial[0], names, 3);
    ImGui::Combo("Object 2 material", &selectedMaterial[1], names, 3);
    ImGui::Checkbox("Object 1 animated sampling", &effectEnabled[0]);
    ImGui::Checkbox("Object 2 animated sampling", &effectEnabled[1]);
    ImGui::SliderFloat("Distortion strength", &effectStrength, 0.0f, 0.25f);
    ImGui::SliderFloat("Distortion speed", &effectSpeed, 0.0f, 5.0f);

    ImGui::SeparatorText("Light visualization");
    ImGui::Checkbox("Show Light Gizmos", &showLightGizmos);

    if (ImGui::CollapsingHeader("Camera", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::SliderFloat3("Camera position", cameraPosition, -10.0f, 10.0f);
        ImGui::SliderFloat2("Camera pitch / yaw", cameraRotation, -89.0f, 89.0f);
        ImGui::SliderFloat("Field of view", &cameraFov, 20.0f, 100.0f);
    }
    if (ImGui::CollapsingHeader("Directional light", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::SliderFloat3("Light direction", lightDirection, -1.0f, 1.0f);
        ImGui::ColorEdit3("Light color", lightColor);
        ImGui::SliderFloat("Light intensity", &lightIntensity, 0.0f, 10.0f);
        ImGui::ColorEdit3("Ambient", ambientColor);
    }
    if (ImGui::CollapsingHeader("Material", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::ColorEdit3("Albedo", materialAlbedo);
        ImGui::ColorEdit3("Specular color", materialSpecular);
        ImGui::SliderFloat("Shininess", &materialShininess, 1.0f, 256.0f);
    }


    if (ImGui::CollapsingHeader("Point Lights", ImGuiTreeNodeFlags_DefaultOpen)) {
        if (ImGui::Button("Add point light") && pointLights.size() < MAX_POINT_LIGHTS)
            pointLights.emplace_back();
        ImGui::SameLine();
        ImGui::Text("%d / %d", static_cast<int>(pointLights.size()), MAX_POINT_LIGHTS);
        for (size_t i = 0; i < pointLights.size();) {
            ImGui::PushID(static_cast<int>(i));
            ImGui::Separator();
            ImGui::Text("Point light %d", static_cast<int>(i + 1));
            ImGui::SliderFloat3("Position", pointLights[i].position, -5.0f, 5.0f);
            ImGui::ColorEdit3("Color", pointLights[i].color);
            ImGui::SliderFloat("Intensity", &pointLights[i].intensity, 0.0f, 20.0f);
            const bool remove = ImGui::Button("Remove");
            ImGui::PopID();
            if (remove) pointLights.erase(pointLights.begin() + i);
            else ++i;
        }
    }

    if (ImGui::CollapsingHeader("Spot Lights", ImGuiTreeNodeFlags_DefaultOpen)) {
        if (ImGui::Button("Add spot light") && spotLights.size() < MAX_SPOT_LIGHTS)
            spotLights.emplace_back();
        ImGui::SameLine();
        ImGui::Text("%d / %d", static_cast<int>(spotLights.size()), MAX_SPOT_LIGHTS);
        for (size_t i = 0; i < spotLights.size();) {
            ImGui::PushID(static_cast<int>(1000 + i));
            ImGui::Separator();
            ImGui::Text("Spot light %d", static_cast<int>(i + 1));
            ImGui::SliderFloat3("Position", spotLights[i].position, -5.0f, 5.0f);
            ImGui::SliderFloat3("Direction", spotLights[i].direction, -1.0f, 1.0f);
            ImGui::ColorEdit3("Color", spotLights[i].color);
            ImGui::SliderFloat("Intensity", &spotLights[i].intensity, 0.0f, 30.0f);
            ImGui::SliderFloat("Inner angle", &spotLights[i].innerAngle, 1.0f, 85.0f);
            ImGui::SliderFloat("Outer angle", &spotLights[i].outerAngle, 1.0f, 89.0f);
            if (spotLights[i].outerAngle < spotLights[i].innerAngle)
                spotLights[i].outerAngle = spotLights[i].innerAngle;
            const bool remove = ImGui::Button("Remove spot light");
            ImGui::PopID();
            if (remove) spotLights.erase(spotLights.begin() + i);
            else ++i;
        }
    }

    ImGui::Text("Truncated regular tetrahedron");
    ImGui::Separator();

    ImGui::Text("Rotation");
    ImGui::Checkbox("Auto rotation", &autoRotate);
    ImGui::SliderFloat(
        "Rotation speed",
        &rotationSpeed,
        0.0f,
        3.0f
    );

    ImGui::Separator();

    ImGui::Text("Scale");
    ImGui::SliderFloat(
        "Object scale",
        &objectScale,
        0.1f,
        0.8f
    );

    ImGui::Separator();

    ImGui::Text("Position");
    ImGui::SliderFloat("X", &positionX, -0.5f, 0.5f);
    ImGui::SliderFloat("Y", &positionY, -0.5f, 0.5f);
    ImGui::SliderFloat("Z", &positionZ, -0.5f, 0.5f);

	ImGui::Separator();
	ImGui::Text("Manual rotation (degrees)");

	ImGui::SliderFloat("Rotation X", &manualRotationX, -180.0f, 180.0f);
	ImGui::SliderFloat("Rotation Y", &manualRotationY, -180.0f, 180.0f);
	ImGui::SliderFloat("Rotation Z", &manualRotationZ, -180.0f, 180.0f);

	ImGui::Separator();
	ImGui::Text("Stretch");

	ImGui::SliderFloat("Stretch X", &stretchX, 0.2f, 3.0f);
	ImGui::SliderFloat("Stretch Y", &stretchY, 0.2f, 3.0f);
	ImGui::SliderFloat("Stretch Z", &stretchZ, 0.2f, 3.0f);

	ImGui::Separator();

	ImGui::Separator();
	ImGui::Text("Trajectory animation");

	ImGui::Checkbox("Play trajectory", &trajectoryEnabled);

	ImGui::SliderFloat(
		"Trajectory speed",
		&trajectorySpeed,
		0.0f,
		3.0f
	);

	ImGui::SliderFloat(
		"Trajectory radius",
		&trajectoryRadius,
		0.0f,
		1.5f
	);

	ImGui::SliderFloat(
		"Trajectory height",
		&trajectoryHeight,
		0.0f,
		1.0f
	);

	if (ImGui::Button("Restart trajectory")) {
		trajectoryTime = 0.0f;
	}

	ImGui::Separator();
	ImGui::Text("Figure color");

	ImGui::ColorEdit3("Color", figureColor);

	ImGui::Text("Projection");

	if (ImGui::RadioButton("Perspective", perspectiveProjection)) {
    perspectiveProjection = true;
	}

	ImGui::SameLine();

	if (ImGui::RadioButton("Orthographic", !perspectiveProjection)) {
		perspectiveProjection = false;
	}

    if (ImGui::Button("Reset")) {
        rotationAngle = 0.0f;
        rotationSpeed = 0.7f;
        autoRotate = true;
		perspectiveProjection = true;

        objectScale = 0.38f;

        positionX = 0.0f;
        positionY = 0.0f;
        positionZ = 0.0f;

		manualRotationX = 0.0f;
		manualRotationY = 0.0f;
		manualRotationZ = 0.0f;

		stretchX = 1.0f;
		stretchY = 1.0f;
		stretchZ = 1.0f;

		trajectoryEnabled = true;
		trajectoryTime = 0.0f;
		trajectorySpeed = 0.7f;
		trajectoryRadius = 0.35f;
		trajectoryHeight = 0.3f;

		figureColor[0] = 1.0f;
		figureColor[1] = 1.0f;
		figureColor[2] = 1.0f;
    }

    ImGui::End();
}

Matrix4 multiplyMatrices(
    const Matrix4& a,
    const Matrix4& b
) {
    Matrix4 result{};

    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            for (int k = 0; k < 4; ++k) {
                result[col * 4 + row] +=
                    a[k * 4 + row] *
                    b[col * 4 + k];
            }
        }
    }

    return result;
}

Matrix4 createProjection(
    bool perspective,
    float aspect
) {
    Matrix4 result{};

    const float nearPlane = 0.1f;
    const float farPlane = 100.0f;

    if (perspective) {
        const float fov = cameraFov * 3.14159265f / 180.0f;
        const float f = 1.0f / std::tan(fov / 2.0f);

        result[0] = f / aspect;
        result[5] = -f;
        result[10] =
            farPlane / (nearPlane - farPlane);
        result[11] = -1.0f;
        result[14] =
            (farPlane * nearPlane) /
            (nearPlane - farPlane);
    } else {
        const float height = 2.5f;
        const float width = height * aspect;

        result[0] = 2.0f / width;
        result[5] = -2.0f / height;
        result[10] = 1.0f / (nearPlane - farPlane);
        result[14] =
            nearPlane / (nearPlane - farPlane);
        result[15] = 1.0f;
    }

    return result;
}


using Vec3 = std::array<float,3>;
Vec3 sub(Vec3 a,Vec3 b){return {a[0]-b[0],a[1]-b[1],a[2]-b[2]};}
Vec3 cross(Vec3 a,Vec3 b){return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};}
float dot(Vec3 a,Vec3 b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
Vec3 norm(Vec3 a){float n=std::sqrt(dot(a,a));if(n<0.0001f)return {0,-1,0};return {a[0]/n,a[1]/n,a[2]/n};}
Matrix4 lookAt(Vec3 eye,Vec3 target){
    Vec3 f=norm(sub(target,eye));
    Vec3 up=std::abs(f[1])>0.98f?Vec3{0,0,1}:Vec3{0,1,0};
    Vec3 right=norm(cross(f,up));
    Vec3 realUp=cross(right,f);
    return {right[0],realUp[0],-f[0],0,
            right[1],realUp[1],-f[1],0,
            right[2],realUp[2],-f[2],0,
            -dot(right,eye),-dot(realUp,eye),dot(f,eye),1};
}
Matrix4 ortho(float half,float nearZ,float farZ){
    Matrix4 m{};
    m[0]=1/half; m[5]=-1/half;
    m[10]=1/(nearZ-farZ);m[14]=nearZ/(nearZ-farZ);m[15]=1;
    return m;
}
Matrix4 spotProjection(float outerAngle){
    Matrix4 m{};
    float f=1/std::tan(outerAngle*3.14159265f/180.0f);
    m[0]=f;m[5]=-f;m[10]=12.0f/(0.1f-12.0f);
    m[11]=-1;m[14]=12.0f*0.1f/(0.1f-12.0f);
    return m;
}
void shadowBarrier(VkCommandBuffer cb,VkImage img,VkImageLayout oldL,VkImageLayout newL,
                   VkAccessFlags src,VkAccessFlags dst,VkPipelineStageFlags srcStage,VkPipelineStageFlags dstStage){
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.srcAccessMask=src;b.dstAccessMask=dst;b.oldLayout=oldL;b.newLayout=newL;
    b.srcQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;b.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;
    b.image=img;b.subresourceRange.aspectMask=VK_IMAGE_ASPECT_DEPTH_BIT;
    b.subresourceRange.levelCount=1;b.subresourceRange.layerCount=1;
    vkCmdPipelineBarrier(cb,srcStage,dstStage,0,0,nullptr,0,nullptr,1,&b);
}

void render(const graphics::internal::FrameData& fd) {
    auto& context = graphics::internal::context;

    vkQueueWaitIdle(context.graphics_queue);
    if (vkResetCommandBuffer(fd.command_buffer, 0) != VK_SUCCESS) {
        return;
    }

    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

    if (vkBeginCommandBuffer(fd.command_buffer, &beginInfo) != VK_SUCCESS) {
        return;
    }

	const float toRadians = 3.14159265f / 180.0f;

	const float ax = manualRotationX * toRadians
				+ rotationAngle * 0.6f;
	const float ay = manualRotationY * toRadians
				+ rotationAngle;
	const float az = manualRotationZ * toRadians;

	const float cx = std::cos(ax);
	const float sx = std::sin(ax);

	const float cy = std::cos(ay);
	const float sy = std::sin(ay);

	const float cz = std::cos(az);
	const float sz = std::sin(az);

	const Matrix4 scaling = {
		objectScale * stretchX, 0, 0, 0,
		0, objectScale * stretchY, 0, 0,
		0, 0, objectScale * stretchZ, 0,
		0, 0, 0, 1
	};

	const Matrix4 rotationX = {
		1, 0, 0, 0,
		0, cx, sx, 0,
		0, -sx, cx, 0,
		0, 0, 0, 1
	};

	const Matrix4 rotationY = {
		cy, 0, -sy, 0,
		0, 1, 0, 0,
		sy, 0, cy, 0,
		0, 0, 0, 1
	};

	const Matrix4 rotationZ = {
		cz, sz, 0, 0,
		-sz, cz, 0, 0,
		0, 0, 1, 0,
		0, 0, 0, 1
	};

	const float t = trajectoryTime;

	const float trajectoryX =
		trajectoryRadius * std::sin(t);

	const float trajectoryY =
		trajectoryRadius * 0.5f * std::sin(2.0f * t);

	const float trajectoryZ =
		trajectoryHeight * std::cos(t);

	const Matrix4 translation = {
		1, 0, 0, 0,
		0, 1, 0, 0,
		0, 0, 1, 0,

		positionX + trajectoryX,
		positionY + trajectoryY,
		positionZ + trajectoryZ,
		1
	};

	const Matrix4 model = multiplyMatrices(
		translation,
		multiplyMatrices(
			rotationZ,
			multiplyMatrices(
				rotationY,
				multiplyMatrices(rotationX, scaling)
			)
		)
	);

    const float pitch = cameraRotation[0] * toRadians;
    const float yaw = cameraRotation[1] * toRadians;
    const float cp = std::cos(pitch), sp = std::sin(pitch);
    const float cyaw = std::cos(yaw), syaw = std::sin(yaw);
    const Matrix4 inverseTranslation = {
        1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0,
        -cameraPosition[0], -cameraPosition[1], -cameraPosition[2], 1
    };
    const Matrix4 inverseYaw = {
        cyaw, 0, syaw, 0, 0, 1, 0, 0, -syaw, 0, cyaw, 0, 0, 0, 0, 1
    };
    const Matrix4 inversePitch = {
        1, 0, 0, 0, 0, cp, -sp, 0, 0, sp, cp, 0, 0, 0, 0, 1
    };
    const Matrix4 view = multiplyMatrices(inversePitch,
        multiplyMatrices(inverseYaw, inverseTranslation));

	const float aspect =
		static_cast<float>(context.swapchain_extent.width) /
		static_cast<float>(context.swapchain_extent.height);

	const Matrix4 projection =
		createProjection(perspectiveProjection, aspect);

    // Push constants now contain view-projection, model is stored per object.
    const Matrix4 vp = multiplyMatrices(projection, view);
    struct PushConstants { Matrix4 mvp; float colorMultiplier[4]; };
    PushConstants pushConstants{};
    pushConstants.colorMultiplier[1] = elapsedTime * effectSpeed;
    pushConstants.colorMultiplier[2] = effectStrength;

    PointLightsGPU gpuPoints{};
    gpuPoints.count = static_cast<uint32_t>(pointLights.size());
    for (uint32_t i = 0; i < gpuPoints.count; ++i) {
        for (int k = 0; k < 3; ++k) {
            gpuPoints.values[i][k] = pointLights[i].position[k];
            gpuPoints.values[i][4 + k] = pointLights[i].color[k];
        }
        gpuPoints.values[i][7] = pointLights[i].intensity;
    }
    void* pointsMapped = nullptr;
    if (vmaMapMemory(context.allocator, pointLightsAllocation, &pointsMapped) == VK_SUCCESS) {
        std::memcpy(pointsMapped, &gpuPoints, sizeof(gpuPoints));
        vmaFlushAllocation(context.allocator, pointLightsAllocation, 0, sizeof(gpuPoints));
        vmaUnmapMemory(context.allocator, pointLightsAllocation);
    }

    SpotLightsGPU gpuSpots{};
    gpuSpots.count = static_cast<uint32_t>(spotLights.size());
    constexpr float DEG_TO_RAD = 3.14159265358979323846f / 180.0f;
    for (uint32_t i = 0; i < gpuSpots.count; ++i) {
        const auto& light = spotLights[i];
        for (int k = 0; k < 3; ++k) {
            gpuSpots.values[i][k] = light.position[k];
            gpuSpots.values[i][4 + k] = light.direction[k];
            gpuSpots.values[i][8 + k] = light.color[k];
        }
        gpuSpots.values[i][3] = light.intensity;
        gpuSpots.values[i][7] = std::cos(light.innerAngle * DEG_TO_RAD);
        gpuSpots.values[i][11] = std::cos(light.outerAngle * DEG_TO_RAD);
    }
    void* spotsMapped = nullptr;
    if (vmaMapMemory(context.allocator, spotLightsAllocation, &spotsMapped) == VK_SUCCESS) {
        std::memcpy(spotsMapped, &gpuSpots, sizeof(gpuSpots));
        vmaFlushAllocation(context.allocator, spotLightsAllocation, 0, sizeof(gpuSpots));
        vmaUnmapMemory(context.allocator, spotLightsAllocation);
    }

    SceneUniform scene{};
    scene.viewProjection = vp;
    Vec3 sunDir=norm({lightDirection[0],lightDirection[1],lightDirection[2]});
    Vec3 sunEye={-sunDir[0]*8.0f, -sunDir[1]*8.0f, -sunDir[2]*8.0f};
    scene.shadowVP[0]=multiplyMatrices(ortho(shadowArea*0.5f,0.1f,25.0f),lookAt(sunEye,{0,0,0}));
    if (!spotLights.empty()) {
        auto& sl=spotLights.front();
        Vec3 eye={sl.position[0],sl.position[1],sl.position[2]};
        Vec3 dir=norm({sl.direction[0],sl.direction[1],sl.direction[2]});
        scene.shadowVP[1]=multiplyMatrices(spotProjection(sl.outerAngle),lookAt(eye,{eye[0]+dir[0],eye[1]+dir[1],eye[2]+dir[2]}));
    } else scene.shadowVP[1]=scene.shadowVP[0];
    for (int k = 0; k < 3; ++k) {
        scene.cameraPosition[k] = cameraPosition[k];
        scene.lightDirection[k] = lightDirection[k];
        scene.lightColorIntensity[k] = lightColor[k];
        scene.ambient[k] = ambientColor[k];
    }
    scene.lightColorIntensity[3] = lightIntensity;
    void* sceneMapped = nullptr;
    if (vmaMapMemory(context.allocator, sceneUniformAllocation, &sceneMapped) == VK_SUCCESS) {
        std::memcpy(sceneMapped, &scene, sizeof(scene));
        vmaFlushAllocation(context.allocator, sceneUniformAllocation, 0, sizeof(scene));
        vmaUnmapMemory(context.allocator, sceneUniformAllocation);
    }
    ObjectUniform objectUniforms[3]{};
    for (int i=0;i<2;++i) {
        const Matrix4 objectOffset={1,0,0,0, 0,1,0,0, 0,0,1,0,
                                    i==0?-1.15f:1.15f,0,0,1};
        auto& u=objectUniforms[i];
        u.model=multiplyMatrices(objectOffset,model);
        const float tint[3]={1.0f,i==0?1.0f:0.65f,i==0?1.0f:0.75f};
        for(int k=0;k<3;++k){u.tint[k]=tint[k];u.albedo[k]=materialAlbedo[k];u.specular[k]=materialSpecular[k];}
        u.tint[3]=1.0f;u.specular[3]=materialShininess;
    }
    objectUniforms[2].model={1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1};
    for(int k=0;k<3;++k){objectUniforms[2].tint[k]=1;objectUniforms[2].albedo[k]=1;objectUniforms[2].specular[k]=0.1f;}
    objectUniforms[2].specular[3]=16;
    void* objectMapped=nullptr;
    if(vmaMapMemory(context.allocator,objectUniformAllocation,&objectMapped)!=VK_SUCCESS)
        throw std::runtime_error("Cannot map object UBO");
    for(int i=0;i<3;++i) std::memcpy(static_cast<uint8_t*>(objectMapped)+objectStride*i,&objectUniforms[i],sizeof(ObjectUniform));
    vmaFlushAllocation(context.allocator,objectUniformAllocation,0,objectStride*3);
    vmaUnmapMemory(context.allocator,objectUniformAllocation);

    // Depth-only dynamic rendering, performed before the normal render pass.
    static bool firstShadowFrame=true;
    for(int light=0;light<2;++light) {
        VkImageLayout oldLayout=firstShadowFrame?VK_IMAGE_LAYOUT_UNDEFINED:VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
        shadowBarrier(fd.command_buffer,shadowImages[light],oldLayout,VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
            firstShadowFrame?0:VK_ACCESS_SHADER_READ_BIT,VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            firstShadowFrame?VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT:VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT);
        VkRenderingAttachmentInfo depth{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        depth.imageView=shadowViews[light];depth.imageLayout=VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
        depth.loadOp=VK_ATTACHMENT_LOAD_OP_CLEAR;depth.storeOp=VK_ATTACHMENT_STORE_OP_STORE;
        depth.clearValue.depthStencil={1.0f,0};
        VkRenderingInfo info{VK_STRUCTURE_TYPE_RENDERING_INFO};
        info.renderArea.extent={SHADOW_SIZE,SHADOW_SIZE};info.layerCount=1;
        info.pDepthAttachment=&depth;
        vkCmdBeginRendering(fd.command_buffer,&info);
        vkCmdBindPipeline(fd.command_buffer,VK_PIPELINE_BIND_POINT_GRAPHICS,shadowPipeline);
        VkViewport shadowViewport{0,0,float(SHADOW_SIZE),float(SHADOW_SIZE),0,1};
        VkRect2D shadowScissor{{0,0},{SHADOW_SIZE,SHADOW_SIZE}};
        vkCmdSetViewport(fd.command_buffer,0,1,&shadowViewport);
        vkCmdSetScissor(fd.command_buffer,0,1,&shadowScissor);
        vkCmdSetDepthBias(fd.command_buffer,shadowBias,0,shadowSlopeBias);
        VkDeviceSize zero=0;
        vkCmdBindVertexBuffers(fd.command_buffer,0,1,&vertexBuffer,&zero);
        vkCmdBindIndexBuffer(fd.command_buffer,indexBuffer,0,VK_INDEX_TYPE_UINT32);
        vkCmdBindDescriptorSets(fd.command_buffer,VK_PIPELINE_BIND_POINT_GRAPHICS,pipelineLayout,0,1,&sceneDescriptorSet,0,nullptr);
        for(int i=0;i<3;++i){
            uint32_t offset=uint32_t(objectStride*i);
            int material=i==2?2:selectedMaterial[i];
            vkCmdBindDescriptorSets(fd.command_buffer,VK_PIPELINE_BIND_POINT_GRAPHICS,pipelineLayout,1,1,&materialDescriptorSets[material],1,&offset);
            // Shadow shader reads the selected light's VP through a push-constant flag.
            struct ShadowPush{Matrix4 unused;float params[4];} sp{};
            sp.params[3]=float(light);
            vkCmdPushConstants(fd.command_buffer,pipelineLayout,VK_SHADER_STAGE_VERTEX_BIT|VK_SHADER_STAGE_FRAGMENT_BIT,0,sizeof(sp),&sp);
            vkCmdDrawIndexed(fd.command_buffer,objectIndexCount[i],1,objectFirstIndex[i],0,0);
        }
        vkCmdEndRendering(fd.command_buffer);
        shadowBarrier(fd.command_buffer,shadowImages[light],VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT,
            VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
    }
    firstShadowFrame=false;

    VkClearValue clearValues[2]{};
    clearValues[0].color = {{0.12f, 0.16f, 0.23f, 1.0f}};
    clearValues[1].depthStencil = {1.0f, 0};

    VkRenderPassBeginInfo renderPassInfo{};
    renderPassInfo.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    renderPassInfo.renderPass = context.render_pass;
    renderPassInfo.framebuffer = fd.framebuffer;
    renderPassInfo.renderArea.offset = {0, 0};
    renderPassInfo.renderArea.extent = context.swapchain_extent;
    renderPassInfo.clearValueCount = 2;
    renderPassInfo.pClearValues = clearValues;

    vkCmdBeginRenderPass(
        fd.command_buffer,
        &renderPassInfo,
        VK_SUBPASS_CONTENTS_INLINE
    );


	vkCmdBindPipeline(
		fd.command_buffer,
		VK_PIPELINE_BIND_POINT_GRAPHICS,
		graphicsPipeline
	);

	VkViewport viewport{};
	viewport.x = 0.0f;
	viewport.y = 0.0f;
	viewport.width =
		static_cast<float>(context.swapchain_extent.width);
	viewport.height =
		static_cast<float>(context.swapchain_extent.height);
	viewport.minDepth = 0.0f;
	viewport.maxDepth = 1.0f;

	vkCmdSetViewport(fd.command_buffer, 0, 1, &viewport);

	VkRect2D scissor{};
	scissor.offset = {0, 0};
	scissor.extent = context.swapchain_extent;

	vkCmdSetScissor(fd.command_buffer, 0, 1, &scissor);

	VkBuffer buffers[] = {vertexBuffer};
	VkDeviceSize offsets[] = {0};

	vkCmdBindVertexBuffers(
		fd.command_buffer,
		0,
		1,
		buffers,
		offsets
	);

	vkCmdBindIndexBuffer(
		fd.command_buffer,
		indexBuffer,
		0,
		VK_INDEX_TYPE_UINT32
	);


    vkCmdBindDescriptorSets(fd.command_buffer,VK_PIPELINE_BIND_POINT_GRAPHICS,pipelineLayout,0,1,&sceneDescriptorSet,0,nullptr);
    for(int i=0;i<3;++i){
        uint32_t offset=uint32_t(objectStride*i);
        int material=i==2?2:selectedMaterial[i];
        vkCmdBindDescriptorSets(fd.command_buffer,VK_PIPELINE_BIND_POINT_GRAPHICS,pipelineLayout,1,1,&materialDescriptorSets[material],1,&offset);
        pushConstants.colorMultiplier[0]=(i<2 && effectEnabled[i])?1.0f:0.0f;
        pushConstants.colorMultiplier[3]=(sunShadows?1.0f:0.0f)+(spotShadows && !spotLights.empty()?2.0f:0.0f);
        vkCmdPushConstants(fd.command_buffer,pipelineLayout,VK_SHADER_STAGE_VERTEX_BIT|VK_SHADER_STAGE_FRAGMENT_BIT,0,sizeof(PushConstants),&pushConstants);
        vkCmdDrawIndexed(fd.command_buffer,objectIndexCount[i],1,objectFirstIndex[i],0,0);
    }

    if (showLightGizmos) {
        vkCmdBindPipeline(
            fd.command_buffer,
            VK_PIPELINE_BIND_POINT_GRAPHICS,
            lightGizmoTrianglePipeline
        );

        VkBuffer gizmoBuffers[] = {lightGizmoVertexBuffer};
        VkDeviceSize gizmoOffsets[] = {0};

        vkCmdBindVertexBuffers(
            fd.command_buffer,
            0, 1,
            gizmoBuffers,
            gizmoOffsets
        );

        vkCmdBindIndexBuffer(
            fd.command_buffer,
            lightGizmoIndexBuffer,
            0,
            VK_INDEX_TYPE_UINT32
        );

        vkCmdBindDescriptorSets(
            fd.command_buffer,
            VK_PIPELINE_BIND_POINT_GRAPHICS,
            pipelineLayout,
            0, 1,
            &sceneDescriptorSet,
            0, nullptr
        );

        auto drawLightCube = [&](const float* position, const float* color) {
            PushConstants gizmoPush{};

            gizmoPush.mvp = {
                1, 0, 0, 0,
                0, 1, 0, 0,
                0, 0, 1, 0,
                position[0], position[1], position[2], 1
            };

            gizmoPush.colorMultiplier[0] = color[0];
            gizmoPush.colorMultiplier[1] = color[1];
            gizmoPush.colorMultiplier[2] = color[2];
            gizmoPush.colorMultiplier[3] = 1.0f;

            vkCmdPushConstants(
                fd.command_buffer,
                pipelineLayout,
                VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                0,
                sizeof(PushConstants),
                &gizmoPush
            );

            vkCmdDrawIndexed(
                fd.command_buffer,
                lightGizmoTriangleIndexCount,
                1, 0, 0, 0
            );
        };

        for (const auto& light : pointLights) {
            drawLightCube(light.position, light.color);
        }

        for (const auto& light : spotLights) {
            drawLightCube(light.position, light.color);
        }
    }   

    vkCmdEndRenderPass(fd.command_buffer);

    vkEndCommandBuffer(fd.command_buffer);
}

} // namespace application