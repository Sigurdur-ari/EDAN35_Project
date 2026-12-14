#version 410

uniform sampler2D gPosition;
uniform sampler2D gNormal;

// View-space positions of the two point lights (in cm, matching GBufferPosition)
uniform vec3 light_positions[2];
uniform vec3 light_colors[2];
uniform float light_intensities[2];

in VS_OUT {
	vec2 texcoord;
} fs_in;

// Separate unoccluded diffuse lighting contributions (independent of surface diffuse color)
layout (location = 0) out vec4 point_light_0_contribution;
layout (location = 1) out vec4 point_light_1_contribution;

vec3 computePointLight(vec3 fragPos, vec3 N, vec3 lightPos, vec3 lightColor, float lightIntensity)
{
	vec3 toLight = lightPos - fragPos;
	float distSq = max(dot(toLight, toLight), 1.0);
	vec3 L = normalize(toLight);

	float NdotL = max(dot(N, L), 0.0);
	float attenuation = lightIntensity / distSq;

	return lightColor * (NdotL * attenuation);
}

void main()
{
	vec3 fragPos = texture(gPosition, fs_in.texcoord).xyz;

	// Background pixels have no geometry written to GBufferPosition
	if (dot(fragPos, fragPos) < 1e-6) {
		point_light_0_contribution = vec4(0.0);
		point_light_1_contribution = vec4(0.0);
		return;
	}

	vec3 N = normalize(texture(gNormal, fs_in.texcoord).rgb * 2.0 - 1.0);

	vec3 light0 = computePointLight(fragPos, N, light_positions[0], light_colors[0], light_intensities[0]);
	vec3 light1 = computePointLight(fragPos, N, light_positions[1], light_colors[1], light_intensities[1]);

	point_light_0_contribution = vec4(light0, 1.0);
	point_light_1_contribution = vec4(light1, 1.0);
}
