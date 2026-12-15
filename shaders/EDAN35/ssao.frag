#version 410
//
//  ssao.frag
//  CG_Labs
//
//  Created by Sigurður Stefánsson on 5.12.2026.
//

// The ssao texture is the out value of this shader
layout (location = 0) out float ao_scalar;
// The ssdo textures are also out values
layout (location = 1) out vec4 direct_lighting_contribution;
layout (location = 2) out vec4 indirect_bounces_contribution;


uniform sampler2D gPosition;
uniform sampler2D gNormal;
uniform sampler2D texNoise;
// Diffuse texture for ssdo
uniform sampler2D gDiffuse; 

uniform vec3 samples[64];
uniform mat4 projection;

uniform vec2 noiseScale;

in VS_OUT {
	vec2 texcoord;
} fs_in;



// SSDO additions
uniform sampler2D direct_light_texture_1;
uniform sampler2D direct_light_texture_2;

uniform vec3 direct_light_position_1;
uniform vec3 direct_light_position_2;

// Interactable uniforms
uniform int kernelSize;
uniform float radius;
uniform float bias;
uniform float ao_strength;

uniform float do_bias;
uniform int do_steps;
uniform float do_max_dist;
uniform float do_normal_offset;
uniform float do_falloff_start;

uniform float bounce_strength;


float PI = 3.14159265359;



// A ray-marching approach to find occluders towards light
float calculate_visibility(vec3 frag_pos, vec3 normal, vec3 light_pos){
	vec3 initial_pos = frag_pos;
	frag_pos += normal * do_normal_offset;
	vec3 light_dir = normalize(light_pos - frag_pos);
	
	
	float lambda = min(length(light_pos - frag_pos), do_max_dist) / float(do_steps);
	
	
	float occlusion = 0.0;
	
	for(int i = 1; i <= do_steps; i++){
		// Calculate position on ray
		vec3 pos = frag_pos + light_dir * lambda*i;
		
		// Transform into clip-space
		vec4 clip_pos = vec4(pos, 1.0);
		clip_pos = projection * clip_pos;    		// from view to clip-space
		// Check if pos is behind camera
		if (clip_pos.w <= 0.0) {
			break;
		}
		clip_pos.xyz /= clip_pos.w;               	// perspective divide
		clip_pos.xyz = (clip_pos.xyz + 1.0) / 2.0;
		
		// Check if pos leaves the frame
		if (clip_pos.x < 0.0 || clip_pos.x > 1.0 ||
			clip_pos.y < 0.0 || clip_pos.y > 1.0 ||
			clip_pos.z < 0.0 || clip_pos.z > 1.0) {
			break;
		}
		
		// Get position of sample
		vec3 pos_sample = texture(gPosition, clip_pos.xy).xyz;
		
		//
		// SSDO implementation appearance improvement inspired by ideas from AI
		// Calculate occluder distance and compare to radius/max_dist and introduce smoothstep falloff to
		// reduce harsh shadow edges
		//
		
		// Calclulate the distance of the sample from the fragment
		float occluder_dist = length(pos_sample - initial_pos);
		
		// Check if there is an occluder, but make sure that it is within the max_distance
		// Makes current directional occlusion approach look much better than without this.
		if(pos_sample.z >= pos.z + do_bias && occluder_dist <= do_max_dist){
			
			// introduce falloff to fade out shadows of further away objects.
			float falloff = 1.0 - smoothstep(do_max_dist * do_falloff_start, do_max_dist, occluder_dist);
			occlusion = max(occlusion, falloff);
		}
		
	}
	return 1.0 - occlusion;
}
 

// Code heavily inspired from the OpenGL tutorial on ssao
void main() {
	// Get the fragment position from the position texture
	vec3 fragPos = texture(gPosition, fs_in.texcoord).xyz;

	// Early-out for empty background pixels (no geometry written to GBufferPosition)
	if (dot(fragPos, fragPos) < 1e-6) {
		ao_scalar = 1.0;
		direct_lighting_contribution = vec4(0.0);
		indirect_bounces_contribution = vec4(0.0);
		return;
	}
	
	// Get the fragment surface normal from the normal texture and map it back to [-1, 1] and normalize
	vec3 normal = texture(gNormal, fs_in.texcoord).rgb * 2.0 - 1.0;
	normal = normalize(normal);
	
	// Get the rotation vector from the noise texture. The texcoord has to be scaled since the noise texture is only 4x4.
	vec3 randomVec = texture(texNoise, fs_in.texcoord * noiseScale).xyz;
	
	// Define the TBN matrix since the samples in the kernel are in tangent space
	// Defined using the rotation vector and known normal
	vec3 tangent = normalize(randomVec - normal * dot(randomVec, normal));
	vec3 bitangent = cross(normal, tangent);
	mat3 TBN = mat3(tangent, bitangent, normal);
	
	// Loop over each sample position in the kernel
	float occlusion = 0.0;
	vec3 indirect_lighting = vec3(0.0);
	
	for(int i = 0; i < kernelSize; ++i)
	{
		// get sample position
		vec3 samplePos = TBN * samples[i]; // from tangent to view-space
		samplePos = fragPos + samplePos * radius; // Place it within the radius from the fragment position
		
		// transform the sample position into clip space
		vec4 offset = vec4(samplePos, 1.0);
		offset = projection * offset;    		// from view to clip-space
		// Check if offset is behind camera
		if(offset.w <= 0.0)
			continue;
		offset.xyz /= offset.w;               	// perspective divide
		offset.xyz = (offset.xyz + 1.0) / 2.0; 	// transform to range [0.0, 1.0]
		
		// Check if offset leaves the visible screen.
		if(offset.x < 0.0 || offset.x > 1.0 ||
		   offset.y < 0.0 || offset.y > 1.0 ||
		   offset.z < 0.0 || offset.z > 1.0){
			continue;
		}
		
		// Find the position/depth of the sample position in the texture
		vec3 sampleDepth = texture(gPosition, offset.xy).xyz;
		
		// Perform a range check to make sure only depth values within the radius affect the ao value
		float rangeCheck = smoothstep(0.0, 1.0, radius / abs(fragPos.z - sampleDepth.z));
		
		//occlusion += (sampleDepth >= samplePos.z + bias ? 1.0 : 0.0) * rangeCheck;
		
		// Check if the offset position is further away than the visible sample position
		// state whether there is an occluder in front of the sample point
		bool is_occluder = sampleDepth.z >= samplePos.z + bias;
		
		// Condition check to accumulate ssao and indirect bounces from valid occluders
		if(is_occluder){
			// Accumulate the AO value
			occlusion += 1.0 * rangeCheck;
			
			// Look up position, normal and color of occluder for indirect bouncing
			vec3 occluder_position = sampleDepth;
			vec3 occluder_normal = texture(gNormal, offset.xy).rgb * 2.0 - 1.0;
			occluder_normal = normalize(occluder_normal);
			vec3 occluder_diffuse_color = texture(gDiffuse, offset.xy).rgb;
			
			// Find direct lighting from each light on occluder
			vec3 occluder_direct_1 = texture(direct_light_texture_1, offset.xy).rgb;
			vec3 occluder_direct_2 = texture(direct_light_texture_2, offset.xy).rgb;
			
			// Find the occluder radiance based on its diffuse color and the direct lighting it recieves.
			vec3 occluder_radiance = occluder_diffuse_color * (occluder_direct_1 + occluder_direct_2);
			
			// find direction from occluder to fragment and its distance
			vec3 occluder_to_frag = fragPos - occluder_position;
			float dist = length(occluder_to_frag);
			occluder_to_frag = normalize(occluder_to_frag);
			
			// Angles between fragment -> occluder and normals
			float cos_frag = max(dot(normal, -occluder_to_frag), 0.0);
			float cos_occ = max(dot(occluder_normal, occluder_to_frag), 0.0);
			
			// AREA COSINE DISTANCE CALCULATIONS
			// Fix gotten from AI, smoothing the res by adding patch_area to the denominator reduces significance of close samples
			float patch_area = (PI * pow(radius, 2)) / kernelSize;
			float res = (patch_area * cos_frag * cos_occ) / (max(pow(dist, 2), 1.0) + patch_area);
			
			// Also add a range check to the bounces like the ssao
			float bounce_range_check = 1.0 - smoothstep(0.0, radius, dist);
			
			// Accumulate the indirect lighting.
			indirect_lighting += occluder_radiance * res * bounce_range_check;
			
		}

	}
	
	// Directional occlusion
	
	// Calculate the visibility
	float light1_vis = calculate_visibility(fragPos, normal, direct_light_position_1);
	float light2_vis = calculate_visibility(fragPos, normal, direct_light_position_2);
	// Fetch direct lighting
	vec3 dir_light1 = texture(direct_light_texture_1, fs_in.texcoord).xyz;
	vec3 dir_light2 = texture(direct_light_texture_2, fs_in.texcoord).xyz;
	
	// Combine direct lighting with visibility
	vec3 direct_lighting = dir_light1 * light1_vis + dir_light2 * light2_vis;
	
	
	
	// Normalize the occlusion value by the size of the kernel and subtract it from 1.0
	// to be able to directly use it as a scalar
	occlusion = 1.0 - (occlusion / kernelSize);

	// Save the occlusion factor of this fragment into the texture
	ao_scalar = pow(occlusion, ao_strength);
	
	// Save direct lighting
	direct_lighting_contribution = vec4(direct_lighting, 1.0);
	
	// Save indirect bounces
	indirect_bounces_contribution = vec4(indirect_lighting * bounce_strength, 1.0);
}

