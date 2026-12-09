#version 410
//
//  ssao.vert
//  CG_Labs
//
//  Created by Sigurður Stefánsson on 5.12.2026.
//

// USES THE SAME TRICK AS THE resolve_deferred.vert SHADER
// Trick from
// https://rauwendaal.net/2014/06/14/rendering-a-screen-covering-triangle-in-opengl/

out VS_OUT {
	vec2 texcoord;
} vs_out;

void main()
{
	float x = -1.0 + float((gl_VertexID & 1) << 2);
	float y = -1.0 + float((gl_VertexID & 2) << 1);
	
	// Create the texcorrd used in the fragment shader mapped to the range [0, 1]
	vs_out.texcoord = (vec2(x, y) + 1.0) / 2.0;

	gl_Position = vec4(x, y, 0.0, 1.0);
}
