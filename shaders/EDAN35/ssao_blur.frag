#version 410
//
//  ssao_blur.frag
//  CG_Labs
//
//  Created by Sigurður Stefánsson on 9.12.2026.
//

// The blurred ssao texture is the out value of this shader
layout (location = 0) out float FragColor;

in VS_OUT {
	vec2 texcoord;
} fs_in;
  
uniform sampler2D ssao_texture;

void main() {
	// Calculate the texel size based on the size of the texture
	vec2 texelSize = 1.0 / vec2(textureSize(ssao_texture, 0));
	
	// Loop over surrounding 4x4 area of the fragment and offsetting the position by 1 texel
	float result = 0.0;
	for (int x = -2; x < 2; ++x)
	{
		for (int y = -2; y < 2; ++y)
		{
			vec2 offset = vec2(float(x), float(y)) * texelSize;
			result += texture(ssao_texture, fs_in.texcoord + offset).r;
		}
	}
	// Average the resulting ao value with the size of the blur filter (4x4)
	FragColor = result / (4.0 * 4.0);
}

