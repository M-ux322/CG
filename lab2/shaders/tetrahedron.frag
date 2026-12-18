#version 450
layout(location = 0) in vec3 fragColor;
layout(location = 1) in vec3 fragNormal;
layout(location = 2) in vec3 fragWorldPos;
layout(location = 0) out vec4 outColor;
layout(set = 0, binding = 0) uniform SceneData {
    mat4 viewProjection;
    vec4 cameraPosition;
    vec4 lightDirection;
    vec4 lightColorIntensity;
    vec4 ambient;
} scene;
layout(set = 0, binding = 1, std430) readonly buffer PointLights {
    uint count;
    uint padding0;
    uint padding1;
    uint padding2;
    vec4 points[];
} pointLights;
layout(set = 0, binding = 2, std430) readonly buffer SpotLights {
    uint count;
    uint padding0;
    uint padding1;
    uint padding2;
    vec4 spots[];
} spotLights;
layout(set = 1, binding = 0) uniform ObjectData {
    mat4 model;
    vec4 tint;
    vec4 albedo;
    vec4 specular;
} objectData;
layout(push_constant) uniform PushConstants {
    mat4 mvp;
    vec4 colorMultiplier;
} pc;
void main() {
    vec3 N = normalize(fragNormal);
    vec3 L = normalize(-scene.lightDirection.xyz);
    vec3 V = normalize(scene.cameraPosition.xyz - fragWorldPos);
    vec3 H = normalize(L + V);
    float diffuse = max(dot(N, L), 0.0);
    float specular = diffuse > 0.0 ? pow(max(dot(N, H), 0.0), objectData.specular.w) : 0.0;
    vec3 base = fragColor * objectData.tint.rgb * pc.colorMultiplier.rgb * objectData.albedo.rgb;
    vec3 light = scene.lightColorIntensity.rgb * scene.lightColorIntensity.a;
    vec3 result = base * scene.ambient.rgb + light *
        (base * diffuse + objectData.specular.rgb * specular);
    for (uint i = 0; i < min(pointLights.count, 32u); ++i) {
        vec3 position = pointLights.points[i * 2u].xyz;
        vec3 color = pointLights.points[i * 2u + 1u].rgb;
        float intensity = pointLights.points[i * 2u + 1u].a;
        vec3 offset = position - fragWorldPos;
        float distanceSquared = max(dot(offset, offset), 0.01);
        vec3 PL = normalize(offset);
        vec3 PH = normalize(PL + V);
        float pd = max(dot(N, PL), 0.0);
        float ps = pd > 0.0
            ? pow(max(dot(N, PH), 0.0), objectData.specular.w) : 0.0;
        result += color * (intensity / distanceSquared) *
            (base * pd + objectData.specular.rgb * ps);
    }
    // Spotlights: inverse-square attenuation and smooth cone edges.
    for (uint i = 0u; i < min(spotLights.count, 16u); ++i) {
        vec3 lightPos = spotLights.spots[i * 3u].xyz;
        float intensity = spotLights.spots[i * 3u].w;
        vec3 spotDir = spotLights.spots[i * 3u + 1u].xyz;
        float cosInner = spotLights.spots[i * 3u + 1u].w;
        vec3 spotColor = spotLights.spots[i * 3u + 2u].rgb;
        float cosOuter = spotLights.spots[i * 3u + 2u].w;

        vec3 toLight = lightPos - fragWorldPos;
        float distanceSquared = max(dot(toLight, toLight), 0.01);
        vec3 SL = normalize(toLight);
        vec3 direction = normalize(spotDir);
        float theta = dot(-SL, direction);
        float cone = smoothstep(cosOuter, cosInner, theta);
        float sd = max(dot(N, SL), 0.0);
        vec3 SH = normalize(SL + V);
        float ss = sd > 0.0
            ? pow(max(dot(N, SH), 0.0), objectData.specular.w)
            : 0.0;
        result += spotColor * (intensity * cone / distanceSquared) *
            (base * sd + objectData.specular.rgb * ss);
    }
    outColor = vec4(result, 1.0);
}
