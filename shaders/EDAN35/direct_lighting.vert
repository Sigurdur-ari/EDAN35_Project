#version 410

// Fullscreen triangle trick (same as resolve_deferred.vert and ssao.vert)
out VS_OUT {
	vec2 texcoord;
} vs_out;

void main()
{
	float x = -1.0 + float((gl_VertexID & 1) << 2);
	float y = -1.0 + float((gl_VertexID & 2) << 1);

	vs_out.texcoord = (vec2(x, y) + 1.0) / 2.0;

	gl_Position = vec4(x, y, 0.0, 1.0);
}
