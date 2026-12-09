#version 410
struct ViewProjTransforms
{
	mat4 world_to_view;
	mat4 view_projection;
	mat4 view_projection_inverse;
};

layout (std140) uniform CameraViewProjTransforms
{
	ViewProjTransforms camera;
};

uniform bool has_diffuse_texture;
uniform bool has_specular_texture;
uniform bool has_normals_texture;
uniform bool has_opacity_texture;
uniform sampler2D diffuse_texture;
uniform sampler2D specular_texture;
uniform sampler2D normals_texture;
uniform sampler2D opacity_texture;
uniform mat4 normal_model_to_world;

in VS_OUT {
	vec3 normal;
	vec2 texcoord;
	vec3 tangent;
	vec3 binormal;
	vec3 position;
} fs_in;

layout (location = 0) out vec4 geometry_diffuse;
layout (location = 1) out vec4 geometry_specular;
layout (location = 2) out vec4 geometry_normal;

// Position texture
layout (location = 3) out vec3 geometry_position;


void main()
{
	if (has_opacity_texture && texture(opacity_texture, fs_in.texcoord).r < 1.0)
		discard;

	// Diffuse color
	geometry_diffuse = vec4(0.0f);
	if (has_diffuse_texture)
		geometry_diffuse = texture(diffuse_texture, fs_in.texcoord);

	// Specular color
	geometry_specular = vec4(0.0f);
	if (has_specular_texture)
		geometry_specular = texture(specular_texture, fs_in.texcoord);

	// Viewspace normal stored in [0, 1] because it is a texture, to be used in ssao
	// NOTE: DIFFERENT FROM THE ORIGINAL NORMAL FROM ASSIGNMENT 2, BUT SAVED TO THE SAME TEXTURE INSTEAD OF THE OTHER ONE
	vec3 viewNormal = normalize(mat3(camera.world_to_view) * mat3(normal_model_to_world) * fs_in.normal);
	geometry_normal.xyz = (viewNormal + 1.0 ) / 2.0;
	
	// Store the view space position in the texture for ssao calculations
	geometry_position = fs_in.position;
}
