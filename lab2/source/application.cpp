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


struct Vertex {
    float position[3];
    float color[3];
    float normal[3];
};

std::vector<Vertex> vertices;
std::vector<uint32_t> indices;

VkBuffer vertexBuffer = VK_NULL_HANDLE;
VmaAllocation vertexAllocation = VK_NULL_HANDLE;

VkBuffer indexBuffer = VK_NULL_HANDLE;
VmaAllocation indexAllocation = VK_NULL_HANDLE;

VkPipeline graphicsPipeline = VK_NULL_HANDLE;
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
VkDescriptorSet objectDescriptorSets[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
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
    float position[3] = {0.0f, 0.0f, 2.0f};
    float direction[3] = {0.0f, 0.0f, -1.0f};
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
VkBuffer objectUniformBuffers[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
VmaAllocation objectUniformAllocations[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};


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

        for (int point : face) {
            Vertex vertex{};

            for (int k = 0; k < 3; ++k) {
                vertex.position[k] = points[point][k];
                vertex.color[k] = (points[point][k] + 1.0f) * 0.5f;
            }

            vertex.normal[0] = nx;
            vertex.normal[1] = ny;
            vertex.normal[2] = nz;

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

bool createGeometryBuffers() {
    const VkDeviceSize vertexSize =
        sizeof(Vertex) * vertices.size();

    const VkDeviceSize indexSize =
        sizeof(uint32_t) * indices.size();

    if (!createBuffer(
            vertexSize,
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
            vertices.data(),
            vertexBuffer,
            vertexAllocation
        )) {
        return false;
    }

    if (!createBuffer(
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

bool createObjectDescriptors() {
    auto& context = graphics::internal::context;
    VkDescriptorSetLayoutBinding sceneBindings[3]{};
    for (uint32_t i = 0; i < 3; ++i) {
        sceneBindings[i].binding = i;
        sceneBindings[i].descriptorType = i == 0 ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
                                                 : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        sceneBindings[i].descriptorCount = 1;
        sceneBindings[i].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    }
    VkDescriptorSetLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layoutInfo.bindingCount = 3;
    layoutInfo.pBindings = sceneBindings;
    if (vkCreateDescriptorSetLayout(context.device, &layoutInfo, nullptr,
                                    &sceneDescriptorLayout) != VK_SUCCESS) return false;

    VkDescriptorSetLayoutBinding objectBinding{};
    objectBinding.binding = 0;
    objectBinding.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    objectBinding.descriptorCount = 1;
    objectBinding.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    layoutInfo.bindingCount = 1;
    layoutInfo.pBindings = &objectBinding;
    if (vkCreateDescriptorSetLayout(context.device, &layoutInfo, nullptr,
                                    &objectDescriptorLayout) != VK_SUCCESS) return false;

    VkDescriptorPoolSize sizes[2]{};
    sizes[0].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    sizes[0].descriptorCount = 3;
    sizes[1].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    sizes[1].descriptorCount = 2;
    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.maxSets = 3;
    poolInfo.poolSizeCount = 2;
    poolInfo.pPoolSizes = sizes;
    if (vkCreateDescriptorPool(context.device, &poolInfo, nullptr,
                               &objectDescriptorPool) != VK_SUCCESS) return false;
    VkDescriptorSetLayout layouts[3] = {
        sceneDescriptorLayout, objectDescriptorLayout, objectDescriptorLayout
    };
    VkDescriptorSet sets[3]{};
    VkDescriptorSetAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    allocInfo.descriptorPool = objectDescriptorPool;
    allocInfo.descriptorSetCount = 3;
    allocInfo.pSetLayouts = layouts;
    if (vkAllocateDescriptorSets(context.device, &allocInfo, sets) != VK_SUCCESS) return false;
    sceneDescriptorSet = sets[0];
    objectDescriptorSets[0] = sets[1];
    objectDescriptorSets[1] = sets[2];

    SceneUniform scene{};
    if (!createBuffer(sizeof(scene), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                      &scene, sceneUniformBuffer, sceneUniformAllocation)) return false;
    // SSBOs have a 16-byte header followed by fixed-capacity arrays.
    PointLightsGPU initialPoints{};
    if (!createBuffer(sizeof(initialPoints), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                      &initialPoints, pointLightsBuffer, pointLightsAllocation)) return false;
    SpotLightsGPU initialSpots{};
    if (!createBuffer(sizeof(initialSpots), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                      &initialSpots, spotLightsBuffer, spotLightsAllocation)) return false;

    VkDescriptorBufferInfo sceneInfos[3]{};
    sceneInfos[0] = {sceneUniformBuffer, 0, sizeof(SceneUniform)};
    sceneInfos[1] = {pointLightsBuffer, 0, sizeof(PointLightsGPU)};
    sceneInfos[2] = {spotLightsBuffer, 0, sizeof(SpotLightsGPU)};
    VkWriteDescriptorSet sceneWrites[3]{};
    for (uint32_t i = 0; i < 3; ++i) {
        sceneWrites[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        sceneWrites[i].dstSet = sceneDescriptorSet;
        sceneWrites[i].dstBinding = i;
        sceneWrites[i].descriptorCount = 1;
        sceneWrites[i].descriptorType = sceneBindings[i].descriptorType;
        sceneWrites[i].pBufferInfo = &sceneInfos[i];
    }
    vkUpdateDescriptorSets(context.device, 3, sceneWrites, 0, nullptr);

    for (int i = 0; i < 2; ++i) {
        ObjectUniform data{};
        data.model = {1,0,0,0, 0,1,0,0, 0,0,1,0,
                      i == 0 ? -1.15f : 1.15f,0,0,1};
        data.tint[0] = 1.0f;
        data.tint[1] = i == 0 ? 1.0f : 0.65f;
        data.tint[2] = i == 0 ? 1.0f : 0.75f;
        data.tint[3] = 1.0f;
        if (!createBuffer(sizeof(data), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                          &data, objectUniformBuffers[i], objectUniformAllocations[i])) return false;
        VkDescriptorBufferInfo info{objectUniformBuffers[i], 0, sizeof(data)};
        VkWriteDescriptorSet write{};
        write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        write.dstSet = objectDescriptorSets[i];
        write.dstBinding = 0;
        write.descriptorCount = 1;
        write.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        write.pBufferInfo = &info;
        vkUpdateDescriptorSets(context.device, 1, &write, 0, nullptr);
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

    VkVertexInputAttributeDescription attributes[3]{};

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

    VkPipelineVertexInputStateCreateInfo vertexInput{};
    vertexInput.sType =
        VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vertexInput.vertexBindingDescriptionCount = 1;
    vertexInput.pVertexBindingDescriptions = &binding;
    vertexInput.vertexAttributeDescriptionCount = 3;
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

    if (!createBuffer(
            sizeof(Vertex) * gizmoVertices.size(),
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
            gizmoVertices.data(),
            lightGizmoVertexBuffer,
            lightGizmoVertexAllocation
        )) {
        return false;
    }

    if (!createBuffer(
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
    createTruncatedTetrahedron();

    if (!createGeometryBuffers()) {
        return false;
    }

    if (!createObjectDescriptors()) {
        return false;
    }

    if (!createGraphicsPipeline()) {
        return false;
    }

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
    for (int i = 0; i < 2; ++i) {
        if (objectUniformBuffers[i] != VK_NULL_HANDLE) {
            vmaDestroyBuffer(context.allocator, objectUniformBuffers[i],
                             objectUniformAllocations[i]);
        }
    }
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

    ImGui::Begin("Lab 2 - Camera and Blinn-Phong");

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
    const PushConstants pushConstants = {
        vp, {figureColor[0], figureColor[1], figureColor[2], 1.0f}
    };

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
    vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                            pipelineLayout, 0, 1, &sceneDescriptorSet, 0, nullptr);
    for (int i = 0; i < 2; ++i) {
        ObjectUniform uniform{};
        const Matrix4 objectOffset = {
            1,0,0,0, 0,1,0,0, 0,0,1,0,
            i == 0 ? -1.15f : 1.15f, 0, 0, 1
        };
        uniform.model = multiplyMatrices(objectOffset, model);
        const float tint[3] = {1.0f, i == 0 ? 1.0f : 0.65f,
                               i == 0 ? 1.0f : 0.75f};
        for (int k = 0; k < 3; ++k) {
            uniform.tint[k] = tint[k];
            uniform.albedo[k] = materialAlbedo[k];
            uniform.specular[k] = materialSpecular[k];
        }
        uniform.tint[3] = 1.0f;
        uniform.specular[3] = materialShininess;
        void* mapped = nullptr;
        if (vmaMapMemory(context.allocator, objectUniformAllocations[i], &mapped) == VK_SUCCESS) {
            std::memcpy(mapped, &uniform, sizeof(uniform));
            vmaFlushAllocation(context.allocator, objectUniformAllocations[i], 0, sizeof(uniform));
            vmaUnmapMemory(context.allocator, objectUniformAllocations[i]);
        }
        vkCmdBindDescriptorSets(
            fd.command_buffer,
            VK_PIPELINE_BIND_POINT_GRAPHICS,
            pipelineLayout,
            1, 1, &objectDescriptorSets[i],
            0, nullptr
        );
        vkCmdPushConstants(
            fd.command_buffer,
            pipelineLayout,
            VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
            0, sizeof(PushConstants), &pushConstants
        );
        vkCmdDrawIndexed(
            fd.command_buffer,
            static_cast<uint32_t>(indices.size()),
            1, 0, 0, 0
        );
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

        // Gizmo vertex shader uses SceneData from descriptor set 0.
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