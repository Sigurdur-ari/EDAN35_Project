#version 410
//
//  ssao_blur.frag
//  CG_Labs
//
//  Created by Sigurður Stefánsson on 9.12.2026.
//

// The blurred ssao texture is the out value of this shader
layout (location = 0) out float FragColor;
layout (location = 1) out vec4 direct_lighting_blur;
layout (location = 2) out vec4 indirect_lighting_blur;

in VS_OUT {
	vec2 texcoord;
} fs_in;
  
uniform sampler2D ssao_texture;

// SSDO textures
uniform sampler2D ssdo_texture;
uniform sampler2D color_bleeding_texture;

void main() {
	// Calculate the texel size based on the size of the texture
	vec2 texelSize = 1.0 / vec2(textureSize(ssao_texture, 0));
	
	// Loop over surrounding 4x4 area of the fragment and offsetting the position by 1 texel
	float result_ssao = 0.0;
	
	vec3 result_ssdo = vec3(0.0);
	vec3 result_indirect = vec3(0.0);
	for (int x = -2; x < 2; ++x)
	{
		for (int y = -2; y < 2; ++y)
		{
			vec2 offset = vec2(float(x), float(y)) * texelSize;
			result_ssao += texture(ssao_texture, fs_in.texcoord + offset).r;
			result_ssdo += texture(ssdo_texture, fs_in.texcoord + offset).rgb;
			result_indirect += texture(color_bleeding_texture, fs_in.texcoord + offset).rgb;
		}
	}
	// Average the resulting ao value with the size of the blur filter (4x4)
	FragColor = result_ssao / (4.0 * 4.0);
	direct_lighting_blur = vec4(result_ssdo / (4.0 * 4.0), 1.0); //vec4(texture(ssdo_texture, fs_in.texcoord).rgb, 1.0);
	indirect_lighting_blur = vec4(result_indirect / (4.0 * 4.0), 1.0);
	
}

