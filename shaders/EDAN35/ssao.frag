#version 410
//
//  ssao.frag
//  CG_Labs
//
//  Created by Sigurður Stefánsson on 5.12.2026.
//

// The ssao texture is the out value of this shader
layout (location = 0) out float FragColor;

uniform sampler2D gPosition;
uniform sampler2D gNormal;
uniform sampler2D texNoise;

uniform vec3 samples[64];
uniform mat4 projection;

uniform vec2 noiseScale;

in VS_OUT {
	vec2 texcoord;
} fs_in;


//SSAO variables
// These can be uniform values to be modifyable in the GUI
int kernelSize = 64;
// These values are in cm, since our program is defined in cm. 
float radius = 50.0;
float bias = 2.0;
 

// Code heavily inspired from the OpenGL tutorial on ssao
void main() {
	// Get the fragment position from the position texture
	vec3 fragPos = texture(gPosition, fs_in.texcoord).xyz;
	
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
	for(int i = 0; i < kernelSize; ++i)
	{
		// get sample position
		vec3 samplePos = TBN * samples[i]; // from tangent to view-space
		samplePos = fragPos + samplePos * radius; // Place it within the radius from the fragment position
		
		// transform the sample position into clip space
		vec4 offset = vec4(samplePos, 1.0);
		offset = projection * offset;    		// from view to clip-space
		offset.xyz /= offset.w;               	// perspective divide
		offset.xyz = (offset.xyz + 1.0) / 2.0; 	// transform to range [0.0, 1.0]
		
		// Find the position/depth of the sample position in the texture
		float sampleDepth = texture(gPosition, offset.xy).z;
		
		// Perform a range check to make sure only depth values within the radius affect the ao value
		float rangeCheck = smoothstep(0.0, 1.0, radius / abs(fragPos.z - sampleDepth));
		// Check if the offset position is further away than the visible sample position
		// and accumulate the occlusion value accordingly
		occlusion += (sampleDepth >= samplePos.z + bias ? 1.0 : 0.0) * rangeCheck;
	}
	// Normalize the occlusion value by the size of the kernel and subtract it from 1.0
	// to be able to directly use it as a scalar
	occlusion = 1.0 - (occlusion / kernelSize);

	// Save the occlusion factor of this fragment into the texture
	FragColor = occlusion;
}

