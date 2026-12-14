#version 410

uniform sampler2D diffuse_texture;
uniform sampler2D point_light_0_texture;
uniform sampler2D point_light_1_texture;

// Add SSAO texture
uniform sampler2D ssao_texture;
// Add SSDO and indirect bounce textures
uniform sampler2D ssdo_texture;
uniform sampler2D indirect_texture;

layout (pixel_center_integer) in vec4 gl_FragCoord;

out vec4 frag_color;

void main()
{
	ivec2 pixel_coord = ivec2(gl_FragCoord.xy);

	vec3 diffuse = texelFetch(diffuse_texture, pixel_coord, 0).rgb;
	vec3 light_0 = texelFetch(point_light_0_texture, pixel_coord, 0).rgb;
	vec3 light_1 = texelFetch(point_light_1_texture, pixel_coord, 0).rgb;

	// Fetch the value in the ssao texture and add it to the final calculation
	float ao = texelFetch(ssao_texture, pixel_coord, 0).r;

	const vec3 ambient = vec3(0.2);
	
	vec3 direct_lighting = texelFetch(ssdo_texture, pixel_coord, 0).rgb;
	
	vec3 indirect_bounces = texelFetch(indirect_texture, pixel_coord, 0).rgb;

	frag_color = vec4((ambient * ao + direct_lighting + indirect_bounces) * diffuse, 1.0);
}
