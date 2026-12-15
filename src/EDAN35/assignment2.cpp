// Do not use intrinsic functions, which allows using `constexpr` on GLM
// functions.
#define GLM_FORCE_PURE 1

#include "assignment2.hpp"

#include "config.hpp"
#include "core/Bonobo.h"
#include "core/FPSCamera.h"
#include "core/helpers.hpp"
#include "core/node.hpp"
#include "core/opengl.hpp"
#include "core/ShaderProgramManager.hpp"

#include <imgui.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <tinyfiledialogs.h>

#include <array>
#include <clocale>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <vector>

#include <random>
#include <iostream>

namespace constant
{
	constexpr float  scale_lengths       = 100.0f; // The scene is expressed in centimetres rather than metres, hence the x100.

	constexpr size_t lights_nb           = 2;
	constexpr float  light_intensity     = 35.0f * (scale_lengths * scale_lengths);
}

namespace
{
	template <class E> constexpr auto toU(E const& e)
	{
		return static_cast<std::underlying_type_t<E>>(e);
	}

	enum class Texture : uint32_t {
		DepthBuffer = 0u,
		GBufferDiffuse,
		GBufferSpecular,
		GBufferWorldSpaceNormal,
		PointLight0,
		PointLight1,
		Result,
		// Add new textures here to the enum class
		GBufferPosition,
		ssaoColorBuffer,
		ssaoBlurColorBuffer,
		ssdoDirectLighting,
		ssdoBlurDirectLighting,
		ssdoIndirectBounces,
		ssdoBlurIndirectBounces,
		Count
	};
	using Textures = std::array<GLuint, toU(Texture::Count)>;
	Textures createTextures(GLsizei framebuffer_width, GLsizei framebuffer_height);

	enum class Sampler : uint32_t {
		Nearest = 0u,
		Linear,
		Mipmaps,
		Count
	};
	using Samplers = std::array<GLuint, toU(Sampler::Count)>;
	Samplers createSamplers();

	enum class FBO : uint32_t {
		GBuffer = 0u,
		LightAccumulation,
		Resolve,
		FinalWithDepth,
		// Add new FBO's here to the enum class
		ssaoFBO,
		ssaoBlurFBO,
		Count
	};
	using FBOs = std::array<GLuint, toU(FBO::Count)>;
	FBOs createFramebufferObjects(Textures const& textures);

	enum class ElapsedTimeQuery : uint32_t {
		GbufferGeneration = 0u,
		DirectLighting,
		SSAO,
		Resolve,
		GUI,
		CopyToFramebuffer,
		Count
	};
	using ElapsedTimeQueries = std::array<GLuint, toU(ElapsedTimeQuery::Count)>;
	ElapsedTimeQueries createElapsedTimeQueries();

	enum class UBO : uint32_t {
		CameraViewProjTransforms = 0u,
		Count
	};
	using UBOs = std::array<GLuint, toU(UBO::Count)>;
	UBOs createUniformBufferObjects();

	struct ViewProjTransforms
	{
		// Add the world to view matrix to the definition
		glm::mat4 world_to_view = glm::mat4(1.0f);
		glm::mat4 view_projection = glm::mat4(1.0f);
		glm::mat4 view_projection_inverse = glm::mat4(1.0f);
	};

	struct GeometryTextureData
	{
		GLuint diffuse_texture_id{ 0u };
		GLuint specular_texture_id{ 0u };
		GLuint normals_texture_id{ 0u };
		GLuint opacity_texture_id{ 0u };
	};


	struct MovableObject
	{
		std::string name;
		std::vector<bonobo::mesh_data> geometry;
		std::vector<GeometryTextureData> texture_data;
		TRSTransformf transform;
	};


	struct GBufferShaderLocations
	{
		GLuint ubo_CameraViewProjTransforms{ 0u };
		GLuint vertex_model_to_world{ 0u };
		GLuint normal_model_to_world{ 0u };
		GLuint diffuse_texture{ 0u };
		GLuint specular_texture{ 0u };
		GLuint normals_texture{ 0u };
		GLuint opacity_texture{ 0u };
		GLuint has_diffuse_texture{ 0u };
		GLuint has_specular_texture{ 0u };
		GLuint has_normals_texture{ 0u };
		GLuint has_opacity_texture{ 0u };
	};
	void fillGBufferShaderLocations(GLuint gbuffer_shader, GBufferShaderLocations& locations);

	struct DirectLightingShaderLocations
	{
		GLuint gPosition{ 0u };
		GLuint gNormal{ 0u };
		GLuint light_positions{ 0u };
		GLuint light_colors{ 0u };
		GLuint light_intensities{ 0u };
	};
	void fillDirectLightingShaderLocations(GLuint direct_lighting_shader, DirectLightingShaderLocations& locations);

	//
	// SSAO shader locations definitions
	//
	struct SSAOShaderLocations
	{
		GLuint GBufferPosition{ 0u };
		GLuint GBufferWorldSpaceNormal{ 0u };
		GLuint NoiseTexture{ 0u };
		GLuint samples{ 0u };
		GLuint projection{ 0u };
		GLuint noiseScale{ 0u };
		GLuint GBufferDiffuse{ 0u };
		GLuint direct_light_texture_1{ 0u };
		GLuint direct_light_texture_2{ 0u };
		GLuint direct_light_position_1{ 0u };
		GLuint direct_light_position_2{ 0u };
		GLuint kernelSize{ 0u };
		GLuint ssao_radius{ 0u };
		GLuint ssao_bias{ 0u };
		GLuint ssao_strength{ 0u };
		GLuint do_bias{ 0u };
		GLuint do_steps{ 0u };
		GLuint do_max_dist{ 0u };
		GLuint do_normal_offset{ 0u };
		GLuint bounce_strength{ 0u };
		GLuint do_falloff_start{ 0u };
	};
	void fillSSAOShaderLocations(GLuint ssao_shader, SSAOShaderLocations& locations);


	//
	// SSAO blur shader locations definitions
	//
	struct SSAOBlurShaderLocations
	{
		GLuint ssaoTexture{ 0u };
		GLuint ssdo_texture{ 0u };
		GLuint color_bleeding_texture{ 0u };
	};
	void fillSSAOBlurShaderLocations(GLuint ssao_blur_shader, SSAOBlurShaderLocations& locations);

	//
	// Resolve shaders
	//
	struct ResolveShaderLocations
	{
		GLuint toggle_ssao{ 0u };
		GLuint toggle_ssdo{ 0u };
		GLuint toggle_bounces{ 0u };
		GLuint toggle_direct_lighting{ 0u };
		GLuint ambient_strength{ 0u };
	};
	void fillResolveShaderLocations(GLuint resolve_shader, ResolveShaderLocations& locations);


} // namespace

edan35::Assignment2::Assignment2(WindowManager& windowManager) :
	mCamera(0.5f * glm::half_pi<float>(),
	        static_cast<float>(config::resolution_x) / static_cast<float>(config::resolution_y),
	        0.01f * constant::scale_lengths, 40.0f * constant::scale_lengths),
	inputHandler(), mWindowManager(windowManager), window(nullptr)
{
	WindowManager::WindowDatum window_datum{ inputHandler, mCamera, config::resolution_x, config::resolution_y, 0, 0, 0, 0};

	window = mWindowManager.CreateGLFWWindow("EDAN35: Assignment 2", window_datum, config::msaa_rate);
	if (window == nullptr) {
		throw std::runtime_error("Failed to get a window: aborting!");
	}

	bonobo::init();
}

edan35::Assignment2::~Assignment2()
{
	bonobo::deinit();
}

// lerp fucntion for ssao, gotten from the OpenGL tutorial on ssao
float lerp(float a, float b, float f)
{
	return a + f * (b - a);
}

void
edan35::Assignment2::run()
{
	// Load the geometry of Sponza
	auto const sponza_geometry = bonobo::loadObjects(config::resources_path("sponza/sponza.obj"));
	if (sponza_geometry.empty()) {
		LogError("Failed to load the Sponza model");
		return;
	}
	std::vector<GeometryTextureData> sponza_geometry_texture_data;
	sponza_geometry_texture_data.reserve(sponza_geometry.size());
	for (auto const& geometry : sponza_geometry) {
		auto const diffuse_texture = geometry.bindings.find("diffuse_texture");
		auto const specular_texture = geometry.bindings.find("specular_texture");
		auto const normals_texture = geometry.bindings.find("normals_texture");
		auto const opacity_texture = geometry.bindings.find("opacity_texture");

		GeometryTextureData data;
		if (diffuse_texture != geometry.bindings.end())
		{
			data.diffuse_texture_id = diffuse_texture->second;
		}
		if (specular_texture != geometry.bindings.end())
		{
			data.specular_texture_id = specular_texture->second;
		}
		if (normals_texture != geometry.bindings.end())
		{
			data.normals_texture_id = normals_texture->second;
		}
		if (opacity_texture != geometry.bindings.end())
		{
			data.opacity_texture_id = opacity_texture->second;
		}
		sponza_geometry_texture_data.emplace_back(std::move(data));
	}

	//
	// Setup movable geometry (starting with a sphere)
	//
	auto const sphere_geometry = bonobo::loadObjects(config::resources_path("scenes/sphere.obj"));
	if (sphere_geometry.empty()) {
		LogError("Failed to load the sphere model");
		return;
	}
	GLuint const sphere_diffuse_texture  = bonobo::loadTexture2D(config::resources_path("planets/2k_earth_daymap.jpg"));
	GLuint const sphere_specular_texture = bonobo::loadTexture2D(config::resources_path("planets/2k_earth_specular_map.png"));
	GLuint const sphere_normals_texture  = bonobo::loadTexture2D(config::resources_path("planets/2k_earth_normal_map.png"));
	uint8_t const white_pixel[4] = { 255u, 255u, 255u, 255u };
	GLuint const sphere_white_texture = bonobo::createTexture(1u, 1u, GL_TEXTURE_2D, GL_RGBA, GL_RGBA, GL_UNSIGNED_BYTE, white_pixel);
	bool sphere_use_white_material = true;

	std::vector<MovableObject> movable_objects;
	{
		MovableObject sphere_object;
		sphere_object.name = "Movable Sphere";
		sphere_object.geometry = sphere_geometry;
		sphere_object.texture_data.reserve(sphere_geometry.size());
		for (std::size_t i = 0; i < sphere_geometry.size(); ++i) {
			GeometryTextureData data;
			data.diffuse_texture_id  = sphere_diffuse_texture;
			data.specular_texture_id = sphere_specular_texture;
			data.normals_texture_id  = sphere_normals_texture;
			sphere_object.texture_data.emplace_back(std::move(data));
		}
		movable_objects.emplace_back(std::move(sphere_object));
	}

	glm::vec3 sphere_position(0.0f, 1.0f, 0.0f); // In metres (scaled by constant::scale_lengths)
	float sphere_scale = 0.4f;                   // Radius in metres
	float sphere_rotation_y = 0.0f;
	float sphere_move_speed = 2.5f;              // Metres per second
	float sphere_anim_time = 0.0f;
	bool sphere_auto_animate = false;
	bool sphere_auto_rotate = true;
	bool sphere_camera_relative = true;

	
	//
	// Setup the camera
	//
	mCamera.mWorld.SetTranslate(glm::vec3(0.0f, 1.0f, 1.8f) * constant::scale_lengths);
	mCamera.mMouseSensitivity = glm::vec2(0.003f);
	mCamera.mMovementSpeed = glm::vec3(3.0f) * constant::scale_lengths; // 3 m/s => 10.8 km/h.

	int framebuffer_width, framebuffer_height;
	glfwGetFramebufferSize(window, &framebuffer_width, &framebuffer_height);

	//
	// Setup OpenGL objects
	// Look further down in this file to see the implementation of those functions.
	//
	Textures const textures = createTextures(framebuffer_width, framebuffer_height);
	FBOs const fbos = createFramebufferObjects(textures);
	Samplers const samplers = createSamplers();
	ElapsedTimeQueries const elapsed_time_queries = createElapsedTimeQueries();
	UBOs const ubos = createUniformBufferObjects();

	//
	// Load all the shader programs used
	//
	ShaderProgramManager program_manager;
	GLuint fallback_shader = 0u;
	program_manager.CreateAndRegisterProgram("Fallback",
	                                         { { ShaderType::vertex, "common/fallback.vert" },
	                                           { ShaderType::fragment, "common/fallback.frag" } },
	                                         fallback_shader);
	if (fallback_shader == 0u) {
		LogError("Failed to load fallback shader");
		return;
	}

	GLuint fill_gbuffer_shader = 0u;
	program_manager.CreateAndRegisterProgram("Fill G-Buffer",
	                                         { { ShaderType::vertex, "EDAN35/fill_gbuffer.vert" },
	                                           { ShaderType::fragment, "EDAN35/fill_gbuffer.frag" } },
	                                         fill_gbuffer_shader);
	if (fill_gbuffer_shader == 0u) {
		LogError("Failed to load G-buffer filling shader");
		return;
	}
	GBufferShaderLocations fill_gbuffer_shader_locations;
	fillGBufferShaderLocations(fill_gbuffer_shader, fill_gbuffer_shader_locations);

	GLuint direct_lighting_shader = 0u;
	program_manager.CreateAndRegisterProgram("Direct lighting",
	                                         { { ShaderType::vertex, "EDAN35/direct_lighting.vert" },
	                                           { ShaderType::fragment, "EDAN35/direct_lighting.frag" } },
	                                         direct_lighting_shader);
	if (direct_lighting_shader == 0u) {
		LogError("Failed to load direct lighting shader");
		return;
	}
	DirectLightingShaderLocations direct_lighting_shader_locations;
	fillDirectLightingShaderLocations(direct_lighting_shader, direct_lighting_shader_locations);

	GLuint resolve_deferred_shader = 0u;
	program_manager.CreateAndRegisterProgram("Resolve deferred",
	                                         { { ShaderType::vertex, "EDAN35/resolve_deferred.vert" },
	                                           { ShaderType::fragment, "EDAN35/resolve_deferred.frag" } },
	                                         resolve_deferred_shader);
	if (resolve_deferred_shader == 0u) {
		LogError("Failed to load deferred resolution shader");
		return;
	}
	ResolveShaderLocations resolve_shader_locations;
	fillResolveShaderLocations(resolve_deferred_shader, resolve_shader_locations);
	// Initiate resolve uniforms
	bool show_direct_lighting = false;
	bool show_ssao = false;
	bool show_ssdo = false;
	bool show_indirect = false;
	glm::vec3 ambient_strength = glm::vec3(0.4f);
	
	
	//
	// load the ssao shader
	//
	GLuint ssao_shader = 0u;
	program_manager.CreateAndRegisterProgram("SSAO",
											 { { ShaderType::vertex, "EDAN35/ssao.vert" },
											   { ShaderType::fragment, "EDAN35/ssao.frag" } },
											 ssao_shader);
	if (ssao_shader == 0u) {
		LogError("Failed to load ssao shader");
		return;
	}
	SSAOShaderLocations ssao_shader_locations;
	fillSSAOShaderLocations(ssao_shader, ssao_shader_locations);
	// Initiate ssao uniform values
	int kernelSize = 64;
	float radius = 50.0;
	float bias = 3.0;
	float ao_strength = 1.0;

	float do_bias = 0.3;
	int do_steps = 50;
	float do_max_dist = 40.0;
	float do_normal_offset = 0.5;
	float do_falloff_start = 0.3;

	float bounce_strength = 1.0;
	
	
	
	//
	// load the ssao blur shader, with the ssao vertex shader
	//
	GLuint ssao_blur_shader = 0u;
	program_manager.CreateAndRegisterProgram("SSAO Blur",
											 { { ShaderType::vertex, "EDAN35/ssao.vert" },
											   { ShaderType::fragment, "EDAN35/ssao_blur.frag" } },
											 ssao_blur_shader);
	if (ssao_blur_shader == 0u) {
		LogError("Failed to load ssao blur shader");
		return;
	}
	SSAOBlurShaderLocations ssao_blur_shader_locations;
	fillSSAOBlurShaderLocations(ssao_blur_shader, ssao_blur_shader_locations);

	ViewProjTransforms camera_view_proj_transforms;

	const GLuint debug_texture_id = bonobo::getDebugTextureID();

	auto const bind_texture_with_sampler = [](GLenum target, unsigned int slot, GLuint program, std::string const& name, GLuint texture, GLuint sampler){
		glActiveTexture(GL_TEXTURE0 + slot);
		glBindTexture(target, texture);
		glUniform1i(glGetUniformLocation(program, name.c_str()), static_cast<GLint>(slot));
		glBindSampler(slot, sampler);
	};


	
	//
	// Setup lights properties (two fixed colored point lights on opposite ends of the Sponza corridor)
	//
	std::array<glm::vec3, constant::lights_nb> lightPositions = {
		glm::vec3(-5.0f, 3.5f, 0.0f), // Left side of corridor (in metres)
		glm::vec3( 5.0f, 3.5f, 0.0f)  // Right side of corridor (in metres)
	};
	std::array<glm::vec3, constant::lights_nb> lightColors = {
		glm::vec3(1.0f, 0.3f, 0.25f), // Warm red-coral
		glm::vec3(0.25f, 0.55f, 1.0f) // Cool blue
	};
	std::array<float, constant::lights_nb> lightIntensities = {
		15.0f,
		15.0f
	};
	


	glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
	glClearDepthf(1.0f);
	glEnable(GL_DEPTH_TEST);
	glEnable(GL_CULL_FACE);


	glBindFramebuffer(GL_READ_FRAMEBUFFER, fbos[toU(FBO::Resolve)]);


	std::array<GLuint64, toU(ElapsedTimeQuery::Count)> pass_elapsed_times{};
	auto lastTime = std::chrono::high_resolution_clock::now();
	bool show_textures = false;

	bool show_logs = true;
	bool show_gui = true;
	bool shader_reload_failed = false;
	bool copy_elapsed_times = true;
	bool first_frame = true;
	bool show_basis = false;
	float basis_thickness_scale = 40.0f;
	float basis_length_scale = 400.0f;
	
	
	
	//
	// Generate normal hemisphere kernel, based on the OpenGL tutorial on ssao
	// A kernel with 64 samples (can be changed) defined in tangent space with the normal pointing in the positive z direction
	// x and y vary in tangent space from -1.0 to 1.0, but z from 0.0 to 1.0, otherwise it would be a sphere.
	//
	std::uniform_real_distribution<float> randomFloats(0.0, 1.0); // random floats between [0.0, 1.0]
	std::default_random_engine generator;
	std::vector<glm::vec3> ssaoKernel;
	for (unsigned int i = 0; i < kernelSize; ++i)
	{
		glm::vec3 sample(
			randomFloats(generator) * 2.0 - 1.0,
			randomFloats(generator) * 2.0 - 1.0,
			randomFloats(generator)
		);
		sample  = glm::normalize(sample);
		sample *= randomFloats(generator);
		 
		// Scale the samples to make samples closer to the fragment have more weight.
		float scale = (float)i / (float)kernelSize;
		scale   = lerp(0.1f, 1.0f, scale * scale);
		sample *= scale;
		ssaoKernel.push_back(sample);
	}


	//
	// ssao noise array, based on the OpenGl tutorial for ssao
	// A 4x4 array with random values between -1.0 and 1.0, used to randomly rotate samples
	// around the z-axis in the ssao calculations
	//
	std::vector<glm::vec3> ssaoNoise;
	for (unsigned int i = 0; i < 16; i++)
	{
		glm::vec3 noise(
			randomFloats(generator) * 2.0 - 1.0,
			randomFloats(generator) * 2.0 - 1.0,
			0.0f);
		ssaoNoise.push_back(noise);
	}
	
	// Create noise texture here because it relies on ssaoNoise and can therefore not be outside the run funciton.
	unsigned int noiseTexture;
	glGenTextures(1, &noiseTexture);
	glBindTexture(GL_TEXTURE_2D, noiseTexture);
	glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, 4, 4, 0, GL_RGB, GL_FLOAT, &ssaoNoise[0]);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
	glBindTexture(GL_TEXTURE_2D, 0);
	

	while (!glfwWindowShouldClose(window)) {
		auto const nowTime = std::chrono::high_resolution_clock::now();
		auto const deltaTimeUs = std::chrono::duration_cast<std::chrono::microseconds>(nowTime - lastTime);
		lastTime = nowTime;

		auto& io = ImGui::GetIO();
		inputHandler.SetUICapture(io.WantCaptureMouse, io.WantCaptureKeyboard);

		glfwPollEvents();
		inputHandler.Advance();
		mCamera.Update(deltaTimeUs, inputHandler);

		
		//
		// Update movable sphere independently from the camera
		//
		{
			float const dt = std::chrono::duration<float>(deltaTimeUs).count();

			if (!inputHandler.IsKeyboardCapturedByUI()) {
				float move_forward = 0.0f;
				float move_right = 0.0f;
				float move_up = 0.0f;

				if ((inputHandler.GetKeycodeState(GLFW_KEY_UP) & PRESSED) || (inputHandler.GetKeycodeState(GLFW_KEY_I) & PRESSED))
					move_forward += 1.0f;
				if ((inputHandler.GetKeycodeState(GLFW_KEY_DOWN) & PRESSED) || (inputHandler.GetKeycodeState(GLFW_KEY_K) & PRESSED))
					move_forward -= 1.0f;
				if ((inputHandler.GetKeycodeState(GLFW_KEY_RIGHT) & PRESSED) || (inputHandler.GetKeycodeState(GLFW_KEY_L) & PRESSED))
					move_right += 1.0f;
				if ((inputHandler.GetKeycodeState(GLFW_KEY_LEFT) & PRESSED) || (inputHandler.GetKeycodeState(GLFW_KEY_J) & PRESSED))
					move_right -= 1.0f;
				if ((inputHandler.GetKeycodeState(GLFW_KEY_PAGE_UP) & PRESSED) || (inputHandler.GetKeycodeState(GLFW_KEY_O) & PRESSED))
					move_up += 1.0f;
				if ((inputHandler.GetKeycodeState(GLFW_KEY_PAGE_DOWN) & PRESSED) || (inputHandler.GetKeycodeState(GLFW_KEY_U) & PRESSED))
					move_up -= 1.0f;

				glm::vec3 move_dir(0.0f);
				if (sphere_camera_relative) {
					glm::vec3 cam_front = mCamera.mWorld.GetFront();
					cam_front.y = 0.0f;
					cam_front = (glm::dot(cam_front, cam_front) > 1e-6f) ? glm::normalize(cam_front) : glm::vec3(0.0f, 0.0f, -1.0f);

					glm::vec3 cam_right = mCamera.mWorld.GetRight();
					cam_right.y = 0.0f;
					cam_right = (glm::dot(cam_right, cam_right) > 1e-6f) ? glm::normalize(cam_right) : glm::vec3(1.0f, 0.0f, 0.0f);

					move_dir = cam_front * move_forward + cam_right * move_right + glm::vec3(0.0f, 1.0f, 0.0f) * move_up;
				} else {
					move_dir = glm::vec3(move_right, move_up, -move_forward);
				}

				if (glm::dot(move_dir, move_dir) > 0.0f) {
					sphere_auto_animate = false;
					sphere_position += glm::normalize(move_dir) * sphere_move_speed * dt;
				}
			}

			if (sphere_auto_animate) {
				sphere_anim_time += dt;
				sphere_position.x = 2.0f * std::cos(sphere_anim_time);
				sphere_position.y = 1.2f + 0.4f * std::sin(2.0f * sphere_anim_time);
				sphere_position.z = 1.0f * std::sin(sphere_anim_time);
			}

			if (sphere_auto_rotate) {
				sphere_rotation_y += 0.6f * dt;
			}

			auto& sphere_transform = movable_objects[0].transform;
			sphere_transform.SetTranslate(sphere_position * constant::scale_lengths);
			sphere_transform.SetRotateY(sphere_rotation_y);
			sphere_transform.SetScale(sphere_scale * constant::scale_lengths);
			for (auto& tex_data : movable_objects[0].texture_data) {
				tex_data.diffuse_texture_id = sphere_use_white_material ? sphere_white_texture : sphere_diffuse_texture;
			}
		}
		

		// Define the world to view camera matrix used to transform the position and normal to view space for ssao
		camera_view_proj_transforms.world_to_view = mCamera.GetWorldToViewMatrix();
		camera_view_proj_transforms.view_projection = mCamera.GetWorldToClipMatrix();
		camera_view_proj_transforms.view_projection_inverse = mCamera.GetClipToWorldMatrix();

		if (inputHandler.GetKeycodeState(GLFW_KEY_R) & JUST_PRESSED) {
			shader_reload_failed = !program_manager.ReloadAllPrograms();
			if (shader_reload_failed)
			{
				tinyfd_notifyPopup("Shader Program Reload Error",
				                   "An error occurred while reloading shader programs; see the logs for details.\n"
				                   "Rendering is suspended until the issue is solved. Once fixed, just reload the shaders again.",
				                   "error");
			}
			else
			{
				fillGBufferShaderLocations(fill_gbuffer_shader, fill_gbuffer_shader_locations);
				fillDirectLightingShaderLocations(direct_lighting_shader, direct_lighting_shader_locations);
				// Add ssao shaders to hotkey reload
				fillSSAOShaderLocations(ssao_shader, ssao_shader_locations);
				fillSSAOBlurShaderLocations(ssao_blur_shader, ssao_blur_shader_locations);
			}
		}
		if (inputHandler.GetKeycodeState(GLFW_KEY_F3) & JUST_RELEASED)
			show_logs = !show_logs;
		if (inputHandler.GetKeycodeState(GLFW_KEY_0) & JUST_RELEASED)
			show_gui = !show_gui;
		
		// Key bindings for presentation
		// Check whether Shift is held
		bool shiftHeld =
			(inputHandler.GetKeycodeState(GLFW_KEY_LEFT_SHIFT) & PRESSED);

		// SSAO
		if (inputHandler.GetKeycodeState(GLFW_KEY_1) & JUST_RELEASED) {
			if (shiftHeld) {
				show_ssao = !show_ssao;
			} else {
				show_ssao = true;
				show_indirect = false;
				show_ssdo = false;
				show_direct_lighting = false;
			}
		}

		// Directional occlusion
		if (inputHandler.GetKeycodeState(GLFW_KEY_2) & JUST_RELEASED) {
			if (shiftHeld) {
				show_ssdo = !show_ssdo;
			} else {
				show_ssdo = true;
				show_ssao = false;
				show_indirect = false;
				show_direct_lighting = true;

				lightColors[0] = glm::vec3(1.0f, 0.3f, 0.25f);
				lightColors[1] = glm::vec3(0.25f, 0.55f, 1.0f);
			}
		}

		// Indirect illumination
		if (inputHandler.GetKeycodeState(GLFW_KEY_3) & JUST_RELEASED) {
			if (shiftHeld) {
				show_indirect = !show_indirect;
			} else {
				show_indirect = true;
				show_ssao = false;
				show_ssdo = false;
				show_direct_lighting = true;

				lightColors[0] = glm::vec3(1.0f);
				lightColors[1] = glm::vec3(1.0f);
			}
		}

		// Final showcase
		if (inputHandler.GetKeycodeState(GLFW_KEY_4) & JUST_RELEASED) {
			show_indirect = true;
			show_ssao = true;
			show_ssdo = true;
			show_direct_lighting = true;

			lightColors[0] = glm::vec3(1.0f, 0.88f, 0.75f);
			lightColors[1] = glm::vec3(0.75f, 0.88f, 1.0f);
		}
			

		mWindowManager.NewImGuiFrame();

		if (!first_frame && show_gui && copy_elapsed_times) {
			// Copy all timings back from the GPU to the CPU.
			for (GLuint i = 0; i < pass_elapsed_times.size(); ++i) {
				glGetQueryObjectui64v(elapsed_time_queries[i], GL_QUERY_RESULT, pass_elapsed_times.data() + i);
			}
		}


		//
		// Update per-frame changing UBOs.
		//
		glBindBuffer(GL_UNIFORM_BUFFER, ubos[toU(UBO::CameraViewProjTransforms)]);
		glBufferSubData(GL_UNIFORM_BUFFER, 0, sizeof(camera_view_proj_transforms), &camera_view_proj_transforms);
		glBindBuffer(GL_UNIFORM_BUFFER, 0u);


		if (!shader_reload_failed) {
			//
			// Pass 1: Render scene into the g-buffer
			//
			utils::opengl::debug::beginDebugGroup("Fill G-buffer");
			glBeginQuery(GL_TIME_ELAPSED, elapsed_time_queries[toU(ElapsedTimeQuery::GbufferGeneration)]);

			glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fbos[toU(FBO::GBuffer)]);
			glViewport(0, 0, framebuffer_width, framebuffer_height);
			glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
			glClear(GL_DEPTH_BUFFER_BIT | GL_COLOR_BUFFER_BIT);
			// XXX: Is any other clearing needed?

			glUseProgram(fill_gbuffer_shader);
			glUniform1i(fill_gbuffer_shader_locations.diffuse_texture, 0);
			glUniform1i(fill_gbuffer_shader_locations.specular_texture, 1);
			glUniform1i(fill_gbuffer_shader_locations.normals_texture, 2);
			glUniform1i(fill_gbuffer_shader_locations.opacity_texture, 3);

			auto const draw_gbuffer_meshes = [&](std::vector<bonobo::mesh_data> const& geometries,
			                                     std::vector<GeometryTextureData> const& textures_data,
			                                     glm::mat4 const& vertex_model_to_world,
			                                     glm::mat4 const& normal_model_to_world) {
				auto const default_sampler = samplers[toU(Sampler::Nearest)];
				auto const mipmap_sampler = samplers[toU(Sampler::Mipmaps)];

				glUniformMatrix4fv(fill_gbuffer_shader_locations.vertex_model_to_world, 1, GL_FALSE, glm::value_ptr(vertex_model_to_world));
				glUniformMatrix4fv(fill_gbuffer_shader_locations.normal_model_to_world, 1, GL_FALSE, glm::value_ptr(normal_model_to_world));

				for (std::size_t idx = 0; idx < geometries.size(); ++idx)
				{
					auto const& geometry = geometries[idx];
					auto const& texture_data = textures_data[idx];

					utils::opengl::debug::beginDebugGroup(geometry.name);

					glUniform1i(fill_gbuffer_shader_locations.has_diffuse_texture, texture_data.diffuse_texture_id != 0u ? 1 : 0);
					glBindSampler(0u, texture_data.diffuse_texture_id != 0u ? mipmap_sampler : default_sampler);
					glActiveTexture(GL_TEXTURE0);
					glBindTexture(GL_TEXTURE_2D, texture_data.diffuse_texture_id != 0u ? texture_data.diffuse_texture_id : debug_texture_id);

					glUniform1i(fill_gbuffer_shader_locations.has_specular_texture, texture_data.specular_texture_id != 0u ? 1 : 0);
					glBindSampler(1u, texture_data.specular_texture_id != 0u ? mipmap_sampler : default_sampler);
					glActiveTexture(GL_TEXTURE1);
					glBindTexture(GL_TEXTURE_2D, texture_data.specular_texture_id != 0u ? texture_data.specular_texture_id : debug_texture_id);

					glUniform1i(fill_gbuffer_shader_locations.has_normals_texture, texture_data.normals_texture_id != 0u ? 1 : 0);
					glBindSampler(2u, texture_data.normals_texture_id != 0u ? mipmap_sampler : default_sampler);
					glActiveTexture(GL_TEXTURE2);
					glBindTexture(GL_TEXTURE_2D, texture_data.normals_texture_id != 0u ? texture_data.normals_texture_id : debug_texture_id);

					glUniform1i(fill_gbuffer_shader_locations.has_opacity_texture, texture_data.opacity_texture_id != 0u ? 1 : 0);
					glBindSampler(3u, texture_data.opacity_texture_id != 0u ? mipmap_sampler : default_sampler);
					glActiveTexture(GL_TEXTURE3);
					glBindTexture(GL_TEXTURE_2D, texture_data.opacity_texture_id != 0u ? texture_data.opacity_texture_id : debug_texture_id);

					glBindVertexArray(geometry.vao);
					if (geometry.ibo != 0u)
						glDrawElements(geometry.drawing_mode, geometry.indices_nb, GL_UNSIGNED_INT, reinterpret_cast<GLvoid const*>(0x0));
					else
						glDrawArrays(geometry.drawing_mode, 0, geometry.vertices_nb);

					utils::opengl::debug::endDebugGroup();
				}
			};

			draw_gbuffer_meshes(sponza_geometry, sponza_geometry_texture_data, glm::mat4(1.0f), glm::mat4(1.0f));
			for (auto const& obj : movable_objects) {
				auto const vertex_model_to_world = obj.transform.GetMatrix();
				auto const normal_model_to_world = glm::transpose(obj.transform.GetMatrixInverse());
				draw_gbuffer_meshes(obj.geometry, obj.texture_data, vertex_model_to_world, normal_model_to_world);
			}
			glBindTexture(GL_TEXTURE_2D, 0);
			glBindVertexArray(0u);
			glUseProgram(0u);

			glEndQuery(GL_TIME_ELAPSED);
			utils::opengl::debug::endDebugGroup();
			
			/////
			
			
			//
			// Pass 2: Fullscreen direct point lighting (executed before SSAO/SSDO)
			//
			utils::opengl::debug::beginDebugGroup("Direct point lighting");
			glBeginQuery(GL_TIME_ELAPSED, elapsed_time_queries[toU(ElapsedTimeQuery::DirectLighting)]);

			glDisable(GL_DEPTH_TEST);
			glDisable(GL_BLEND);

			glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fbos[toU(FBO::LightAccumulation)]);
			glViewport(0, 0, framebuffer_width, framebuffer_height);
			glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
			glClear(GL_COLOR_BUFFER_BIT);

			glUseProgram(direct_lighting_shader);

			// Transform light positions from world space (cm) into view space (cm) to match GBufferPosition & GBufferNormal
			std::array<glm::vec3, constant::lights_nb> lightPositionsView;
			std::array<float, constant::lights_nb> scaledLightIntensities;
			for (size_t i = 0; i < constant::lights_nb; ++i) {
				glm::vec4 const worldPos(lightPositions[i] * constant::scale_lengths, 1.0f);
				lightPositionsView[i] = glm::vec3(camera_view_proj_transforms.world_to_view * worldPos);
				scaledLightIntensities[i] = lightIntensities[i] * (constant::scale_lengths * constant::scale_lengths);
			}

			glUniform3fv(direct_lighting_shader_locations.light_positions, static_cast<GLsizei>(constant::lights_nb), glm::value_ptr(lightPositionsView[0]));
			glUniform3fv(direct_lighting_shader_locations.light_colors, static_cast<GLsizei>(constant::lights_nb), glm::value_ptr(lightColors[0]));
			glUniform1fv(direct_lighting_shader_locations.light_intensities, static_cast<GLsizei>(constant::lights_nb), scaledLightIntensities.data());

			glActiveTexture(GL_TEXTURE0);
			glBindTexture(GL_TEXTURE_2D, textures[toU(Texture::GBufferPosition)]);
			glBindSampler(0, samplers[toU(Sampler::Nearest)]);
			glUniform1i(direct_lighting_shader_locations.gPosition, 0);

			glActiveTexture(GL_TEXTURE1);
			glBindTexture(GL_TEXTURE_2D, textures[toU(Texture::GBufferWorldSpaceNormal)]);
			glBindSampler(1, samplers[toU(Sampler::Nearest)]);
			glUniform1i(direct_lighting_shader_locations.gNormal, 1);

			bonobo::drawFullscreen();

			glUseProgram(0u);
			glBindSampler(1u, 0u);
			glBindSampler(0u, 0u);

			glEndQuery(GL_TIME_ELAPSED);
			utils::opengl::debug::endDebugGroup();


			//
			// SSAO pass: Calculate the ambient occlusion value at each pixel using a normal based hemisphere.
			//
			utils::opengl::debug::beginDebugGroup("SSAO + SSDO + Blur");
			glBeginQuery(GL_TIME_ELAPSED, elapsed_time_queries[toU(ElapsedTimeQuery::SSAO)]);

			// Initiation, bind the ssao framebuffer, clear the color to white (no ao results in white)
			// and connect the ssao shader
			glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fbos[toU(FBO::ssaoFBO)]);
			glViewport(0, 0, framebuffer_width, framebuffer_height);
			glClearColor(1.0f, 1.0f, 1.0f, 1.0f);
			glClear(GL_COLOR_BUFFER_BIT);
			
			glUseProgram(ssao_shader);
			
			// Bind the normal hemisphere samples as a uniform
			glUniform3fv(ssao_shader_locations.samples, kernelSize, glm::value_ptr(ssaoKernel[0]));
			
			// Bind projection matrix as a uniform
			glm::mat4 projection = camera_view_proj_transforms.view_projection * glm::inverse(camera_view_proj_transforms.world_to_view);
			
			glUniformMatrix4fv(ssao_shader_locations.projection, 1, GL_FALSE, glm::value_ptr(projection));
			
			// Bind the noise scale as a uniform, dynamic with the framebuffer width and height
			// rather than hardcoded like the OpenGL tutorial does.
			glUniform2f(
				ssao_shader_locations.noiseScale,
				static_cast<float>(framebuffer_width) / 4.0f,
				static_cast<float>(framebuffer_height) / 4.0f
			);
			
			
			// Bind the position texture
			glActiveTexture(GL_TEXTURE0);
			glBindTexture(GL_TEXTURE_2D, textures[toU(Texture::GBufferPosition)]);
			glBindSampler(0, samplers[toU(Sampler::Nearest)]);
			glUniform1i(ssao_shader_locations.GBufferPosition, 0);
			
			// Bind the normal texture
			glActiveTexture(GL_TEXTURE1);
			glBindTexture(GL_TEXTURE_2D, textures[toU(Texture::GBufferWorldSpaceNormal)]);
			glBindSampler(1, samplers[toU(Sampler::Nearest)]);
			glUniform1i(ssao_shader_locations.GBufferWorldSpaceNormal, 1);
			
			// Bind the 4x4 noise texture
			glActiveTexture(GL_TEXTURE2);
			glBindTexture(GL_TEXTURE_2D, noiseTexture);
			glBindSampler(2, samplers[toU(Sampler::Nearest)]);
			glUniform1i(ssao_shader_locations.NoiseTexture, 2);
			
			// Bind the g-buffer diffuse texture for SSDO
			glActiveTexture(GL_TEXTURE3);
			glBindTexture(GL_TEXTURE_2D, textures[toU(Texture::GBufferDiffuse)]);
			glBindSampler(3, samplers[toU(Sampler::Nearest)]);
			glUniform1i(ssao_shader_locations.GBufferDiffuse, 3);
			
			// Bind the direct light 1 texture
			glActiveTexture(GL_TEXTURE4);
			glBindTexture(GL_TEXTURE_2D, textures[toU(Texture::PointLight0)]);
			glBindSampler(4, samplers[toU(Sampler::Nearest)]);
			glUniform1i(ssao_shader_locations.direct_light_texture_1, 4);
			
			// Bind the direct light 2 texture
			glActiveTexture(GL_TEXTURE5);
			glBindTexture(GL_TEXTURE_2D, textures[toU(Texture::PointLight1)]);
			glBindSampler(5, samplers[toU(Sampler::Nearest)]);
			glUniform1i(ssao_shader_locations.direct_light_texture_2, 5);
			
			// Bind the light positions
			glUniform3f(ssao_shader_locations.direct_light_position_1, lightPositionsView[0].x, lightPositionsView[0].y, lightPositionsView[0].z);
			
			glUniform3f(ssao_shader_locations.direct_light_position_2, lightPositionsView[1].x, lightPositionsView[1].y, lightPositionsView[1].z);
			
			// Bind interactable uniforms
			glUniform1i(ssao_shader_locations.kernelSize, kernelSize);
			glUniform1f(ssao_shader_locations.ssao_radius, radius);
			glUniform1f(ssao_shader_locations.ssao_bias, bias);
			glUniform1f(ssao_shader_locations.ssao_strength, ao_strength);
			
			glUniform1f(ssao_shader_locations.do_bias, do_bias);
			glUniform1i(ssao_shader_locations.do_steps, do_steps);
			glUniform1f(ssao_shader_locations.do_max_dist, do_max_dist);
			glUniform1f(ssao_shader_locations.do_normal_offset, do_normal_offset);
			glUniform1f(ssao_shader_locations.do_falloff_start, do_falloff_start);
			
			
			glUniform1f(ssao_shader_locations.bounce_strength, bounce_strength);
			
			
			// Draw the framebuffer using the triangle trick as is used in the resolve pass
			bonobo::drawFullscreen();
			
			// Clean up
			glUseProgram(0u);
			glBindSampler(5u, 0u);
			glBindSampler(4u, 0u);
			glBindSampler(3u, 0u);
			glBindSampler(2u, 0u);
			glBindSampler(1u, 0u);
			glBindSampler(0u, 0u);
			
			//
			// Blur the ssao texture
			//
			
			glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fbos[toU(FBO::ssaoBlurFBO)]);
			glViewport(0, 0, framebuffer_width, framebuffer_height);
			glUseProgram(ssao_blur_shader);
			
			glActiveTexture(GL_TEXTURE0);
			glBindTexture(GL_TEXTURE_2D, textures[toU(Texture::ssaoColorBuffer)]);
			glBindSampler(0, samplers[toU(Sampler::Nearest)]);
			glUniform1i(ssao_blur_shader_locations.ssaoTexture, 0);
			
			glActiveTexture(GL_TEXTURE1);
			glBindTexture(GL_TEXTURE_2D, textures[toU(Texture::ssdoDirectLighting)]);
			glBindSampler(1, samplers[toU(Sampler::Nearest)]);
			glUniform1i(ssao_blur_shader_locations.ssdo_texture, 1);
			
			glActiveTexture(GL_TEXTURE2);
			glBindTexture(GL_TEXTURE_2D, textures[toU(Texture::ssdoIndirectBounces)]);
			glBindSampler(2, samplers[toU(Sampler::Nearest)]);
			glUniform1i(ssao_blur_shader_locations.color_bleeding_texture, 2);
			
			bonobo::drawFullscreen();
			
			glUseProgram(0u);
			glBindSampler(2u, 0u);
			glBindSampler(1u, 0u);
			glBindSampler(0u, 0u);

			glEndQuery(GL_TIME_ELAPSED);
			utils::opengl::debug::endDebugGroup();


			//
			// Pass 3: Compute final image using the g-buffer, point lights, and SSAO
			//
			utils::opengl::debug::beginDebugGroup("Resolve");
			glBeginQuery(GL_TIME_ELAPSED, elapsed_time_queries[toU(ElapsedTimeQuery::Resolve)]);

			glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fbos[toU(FBO::Resolve)]);
			glUseProgram(resolve_deferred_shader);
			glViewport(0, 0, framebuffer_width, framebuffer_height);

			bind_texture_with_sampler(GL_TEXTURE_2D, 0, resolve_deferred_shader, "diffuse_texture", textures[toU(Texture::GBufferDiffuse)], samplers[toU(Sampler::Nearest)]);
			bind_texture_with_sampler(GL_TEXTURE_2D, 1, resolve_deferred_shader, "point_light_0_texture", textures[toU(Texture::PointLight0)], samplers[toU(Sampler::Nearest)]);
			bind_texture_with_sampler(GL_TEXTURE_2D, 2, resolve_deferred_shader, "point_light_1_texture", textures[toU(Texture::PointLight1)], samplers[toU(Sampler::Nearest)]);
			bind_texture_with_sampler(GL_TEXTURE_2D, 3, resolve_deferred_shader, "ssao_texture", textures[toU(Texture::ssaoBlurColorBuffer)], samplers[toU(Sampler::Nearest)]);
			bind_texture_with_sampler(GL_TEXTURE_2D, 4, resolve_deferred_shader, "ssdo_texture", textures[toU(Texture::ssdoBlurDirectLighting)], samplers[toU(Sampler::Nearest)]);
			bind_texture_with_sampler(GL_TEXTURE_2D, 5, resolve_deferred_shader, "indirect_texture", textures[toU(Texture::ssdoBlurIndirectBounces)], samplers[toU(Sampler::Nearest)]);
			
			glUniform1i(resolve_shader_locations.toggle_ssao, show_ssao);
			glUniform1i(resolve_shader_locations.toggle_ssdo, show_ssdo);
			glUniform1i(resolve_shader_locations.toggle_bounces, show_indirect);
			glUniform1i(resolve_shader_locations.toggle_direct_lighting, show_direct_lighting);
			glUniform3f(resolve_shader_locations.ambient_strength, ambient_strength.x, ambient_strength.y, ambient_strength.z);
			

			bonobo::drawFullscreen();

			glBindSampler(5, 0u);
			glBindSampler(4, 0u);
			glBindSampler(3, 0u);
			glBindSampler(2, 0u);
			glBindSampler(1, 0u);
			glBindSampler(0, 0u);
			glUseProgram(0u);

			glEnable(GL_DEPTH_TEST);

			glEndQuery(GL_TIME_ELAPSED);
			utils::opengl::debug::endDebugGroup();
		}


		if (show_basis) {
			glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fbos[toU(FBO::FinalWithDepth)]);
		}


		utils::opengl::debug::beginDebugGroup("Draw GUI");
		glBeginQuery(GL_TIME_ELAPSED, elapsed_time_queries[toU(ElapsedTimeQuery::GUI)]);

		//
		// Display 3D helpers
		//
		if (show_basis) {
			bonobo::renderBasis(basis_thickness_scale, basis_length_scale, mCamera.GetWorldToClipMatrix());
		}

		// If the basis was not shown, FBO::Resolve
		// is still bound so there is no need to rebind it.
		if (show_basis) {
			glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fbos[toU(FBO::Resolve)]);
		}

		//
		// Output content of the g-buffer, SSAO, and direct point lights, for debugging purposes
		//
		if (show_textures) {
			bonobo::displayTexture({-0.95f, -0.95f}, {-0.55f, -0.55f}, textures[toU(Texture::GBufferDiffuse)],            samplers[toU(Sampler::Linear)], {0, 1, 2, -1}, glm::uvec2(framebuffer_width, framebuffer_height));
			bonobo::displayTexture({-0.45f, -0.95f}, {-0.05f, -0.55f}, textures[toU(Texture::GBufferSpecular)],           samplers[toU(Sampler::Linear)], {0, 1, 2, -1}, glm::uvec2(framebuffer_width, framebuffer_height));
			bonobo::displayTexture({ 0.05f, -0.95f}, { 0.45f, -0.55f}, textures[toU(Texture::GBufferWorldSpaceNormal)],   samplers[toU(Sampler::Linear)], {0, 1, 2, -1}, glm::uvec2(framebuffer_width, framebuffer_height));
			// Direct lighting buffer
			bonobo::displayTexture({ 0.55f, -0.95f}, { 0.95f, -0.55f}, textures[toU(Texture::ssdoBlurDirectLighting)],               samplers[toU(Sampler::Linear)], {0, 1, 2, -1}, glm::uvec2(framebuffer_width, framebuffer_height));
			
			// Display the ssao buffer, positioned in the top left
			bonobo::displayTexture({-0.95f,  0.55f}, {-0.55f,  0.95f}, textures[toU(Texture::ssaoBlurColorBuffer)],           samplers[toU(Sampler::Linear)], {0, 0, 0, -1}, glm::uvec2(framebuffer_width, framebuffer_height));
			// Display the blurred ssao buffer, positioned top middle-left
			bonobo::displayTexture({-0.45f,  0.55f}, {-0.05f,  0.95f}, textures[toU(Texture::ssdoBlurIndirectBounces)],       samplers[toU(Sampler::Linear)], {0, 1, 2, -1}, glm::uvec2(framebuffer_width, framebuffer_height));
			// Display the two direct point light contribution textures
			bonobo::displayTexture({ 0.05f,  0.55f}, { 0.45f,  0.95f}, textures[toU(Texture::PointLight0)],               samplers[toU(Sampler::Linear)], {0, 1, 2, -1}, glm::uvec2(framebuffer_width, framebuffer_height));
			bonobo::displayTexture({ 0.55f,  0.55f}, { 0.95f,  0.95f}, textures[toU(Texture::PointLight1)],               samplers[toU(Sampler::Linear)], {0, 1, 2, -1}, glm::uvec2(framebuffer_width, framebuffer_height));
		}

		//
		// Reset viewport back to normal
		//
		glViewport(0, 0, framebuffer_width, framebuffer_height);

		bool opened = ImGui::Begin("Render Time", nullptr, ImGuiWindowFlags_None);
		if (opened) {
			ImGui::Text("Frame CPU time: %.3f ms", std::chrono::duration<float, std::milli>(deltaTimeUs).count());

			ImGui::Checkbox("Copy elapsed times back to CPU", &copy_elapsed_times);

			if (ImGui::BeginTable("Pass durations", 2, ImGuiTableFlags_SizingFixedFit))
			{
				ImGui::TableSetupColumn("Pass");
				ImGui::TableSetupColumn("GPU time [ms]");
				ImGui::TableHeadersRow();

				ImGui::TableNextColumn();
				ImGui::Text("Gbuffer gen.");
				ImGui::TableNextColumn();
				ImGui::Text("%.3f", pass_elapsed_times[toU(ElapsedTimeQuery::GbufferGeneration)] / 1000000.0f);

				ImGui::TableNextColumn();
				ImGui::Text("Direct lighting");
				ImGui::TableNextColumn();
				ImGui::Text("%.3f", pass_elapsed_times[toU(ElapsedTimeQuery::DirectLighting)] / 1000000.0f);

				ImGui::TableNextColumn();
				ImGui::Text("SSAO + Blur");
				ImGui::TableNextColumn();
				ImGui::Text("%.3f", pass_elapsed_times[toU(ElapsedTimeQuery::SSAO)] / 1000000.0f);

				ImGui::TableNextColumn();
				ImGui::Text("Resolve");
				ImGui::TableNextColumn();
				ImGui::Text("%.3f", pass_elapsed_times[toU(ElapsedTimeQuery::Resolve)] / 1000000.0f);

				ImGui::TableNextColumn();
				ImGui::Text("GUI");
				ImGui::TableNextColumn();
				ImGui::Text("%.3f", pass_elapsed_times[toU(ElapsedTimeQuery::GUI)] / 1000000.0f);

				ImGui::TableNextColumn();
				ImGui::Text("Copy to framebuffer");
				ImGui::TableNextColumn();
				ImGui::Text("%.3f", pass_elapsed_times[toU(ElapsedTimeQuery::CopyToFramebuffer)] / 1000000.0f);

				ImGui::EndTable();
			}
		}
		ImGui::End();

		opened = ImGui::Begin("Scene Controls", nullptr, ImGuiWindowFlags_None);
		if (opened) {
			ImGui::Checkbox("Show textures", &show_textures);
			ImGui::Separator();
			ImGui::Text("Direct Point Lights");
			for (size_t i = 0; i < constant::lights_nb; ++i) {
				std::string const label_prefix = "Light " + std::to_string(i);
				ImGui::ColorEdit3((label_prefix + " color").c_str(), glm::value_ptr(lightColors[i]));
				ImGui::DragFloat3((label_prefix + " position (m)").c_str(), glm::value_ptr(lightPositions[i]), 0.1f, -20.0f, 20.0f);
				ImGui::SliderFloat((label_prefix + " intensity").c_str(), &lightIntensities[i], 0.0f, 200.0f);
			}
			if (ImGui::Button("Reset lights")) {
				lightPositions[0] = glm::vec3(-5.0f, 2.0f, 0.0f);
				lightPositions[1] = glm::vec3( 5.0f, 2.0f, 0.0f);
				lightColors[0] = glm::vec3(1.0f, 0.3f, 0.25f);
				lightColors[1] = glm::vec3(0.25f, 0.55f, 1.0f);
				lightIntensities[0] = 35.0f;
				lightIntensities[1] = 35.0f;
			}
			ImGui::Separator();
			ImGui::Checkbox("Show basis", &show_basis);
			ImGui::SliderFloat("Basis thickness scale", &basis_thickness_scale, 0.0f, 100.0f);
			ImGui::SliderFloat("Basis length scale", &basis_length_scale, 0.0f, 100.0f);
			ImGui::Separator();
			ImGui::Text("Movable Sphere");
			ImGui::TextDisabled("Camera: WASD + Q/E + LMB");
			ImGui::TextDisabled("Sphere: Arrows (or IJKL) + U/O (PgUp/PgDn)");
			ImGui::DragFloat3("Sphere position (m)", glm::value_ptr(sphere_position), 0.05f, -20.0f, 20.0f);
			ImGui::SliderFloat("Sphere radius (m)", &sphere_scale, 0.1f, 3.0f);
			ImGui::SliderFloat("Sphere speed (m/s)", &sphere_move_speed, 0.5f, 10.0f);
			ImGui::Checkbox("White matte sphere", &sphere_use_white_material);
			ImGui::Checkbox("Camera-relative sphere controls", &sphere_camera_relative);
			ImGui::Checkbox("Auto-animate sphere", &sphere_auto_animate);
			ImGui::Checkbox("Auto-rotate sphere", &sphere_auto_rotate);
			if (ImGui::Button("Reset sphere")) {
				sphere_position = glm::vec3(0.0f, 1.0f, 0.0f);
				sphere_scale = 0.4f;
				sphere_rotation_y = 0.0f;
				sphere_anim_time = 0.0f;
				sphere_auto_animate = false;
			}
		}
		ImGui::End();
		
		// Algorithm gui
		opened = ImGui::Begin("Select Algorithms", nullptr, ImGuiWindowFlags_None);
		if (opened) {
			ImGui::Checkbox("Direct lighting", &show_direct_lighting);
			ImGui::Checkbox("SSAO", &show_ssao);
			ImGui::Checkbox("Directional Occlusion", &show_ssdo);
			ImGui::Checkbox("Indirect bounces / color bleeding", &show_indirect);
			ImGui::Separator();
			ImGui::SliderFloat("Ambient strength", &ambient_strength.r, 0.0f, 1.0f);
			ambient_strength = glm::vec3(ambient_strength.r);
		}
		ImGui::End();
		
		// Algorithm tweaks
		opened = ImGui::Begin("Tweak algorithms", nullptr, ImGuiWindowFlags_None);
		if (opened) {
			ImGui::Text("SSAO parameters");
			ImGui::Separator();
			ImGui::SliderInt("Kernel size", &kernelSize, 4, 64);
			ImGui::SliderFloat("Radius size", &radius, 5.0f, 200.0f);
			ImGui::SliderFloat("Bias", &bias, 0.0f, 10.0f);
			ImGui::SliderFloat("SSAO Strength", &ao_strength, 0.0f, 3.0f);
			if (ImGui::Button("Reset SSAO")) {
				kernelSize = 64;
				radius = 50.0;
				bias = 3.0;
				ao_strength = 1.0;

			}
			ImGui::Separator();
			ImGui::Text("SSDO parameters");
			ImGui::Separator();
			ImGui::SliderInt("Raymarching Steps", &do_steps, 5, 128);
			ImGui::SliderFloat("Max distance", &do_max_dist, 5.0, 200.0);
			ImGui::SliderFloat("SSDO bias", &do_bias, 0.0f, 3.0f);
			ImGui::SliderFloat("Normal Offset", &do_normal_offset, 0.0f, 5.0f);
			ImGui::SliderFloat("Shadow falloff start", &do_falloff_start, 0.0f, 1.0f);
			if (ImGui::Button("Reset SSDO")) {
				do_bias = 0.3;
				do_steps = 50;
				do_max_dist = 40;
				do_normal_offset = 0.5;
			}
			ImGui::Separator();
			ImGui::Text("Bounce parameters");
			ImGui::Separator();
			ImGui::SliderFloat("Bounce Strength", &bounce_strength, 0.0f, 5.0f);
			if (ImGui::Button("Reset Bounces")) {
				bounce_strength = 1.0;
			}
			ImGui::Separator();
		}
		ImGui::End();

		if (show_logs)
			Log::View::Render();
		mWindowManager.RenderImGuiFrame(show_gui);

		glEndQuery(GL_TIME_ELAPSED);
		utils::opengl::debug::endDebugGroup();

		//
		// Blit the result back to the default framebuffer.
		//
		utils::opengl::debug::beginDebugGroup("Copy to default framebuffer");
		glBeginQuery(GL_TIME_ELAPSED, elapsed_time_queries[toU(ElapsedTimeQuery::CopyToFramebuffer)]);

		// FBO::Resolve has already been bound to GL_READ_FRAMEBUFFER before rendering the first frame,
		// as no other frame buffer gets bound to it.
		glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0u);
		glBlitFramebuffer(0, 0, framebuffer_width, framebuffer_height, 0, 0, framebuffer_width, framebuffer_height, GL_COLOR_BUFFER_BIT, GL_NEAREST);

		glEndQuery(GL_TIME_ELAPSED);
		utils::opengl::debug::endDebugGroup();

		glfwSwapBuffers(window);

		first_frame = false;
	}

	glDeleteTextures(1, &sphere_white_texture);
	glDeleteTextures(1, &sphere_diffuse_texture);
	glDeleteTextures(1, &sphere_specular_texture);
	glDeleteTextures(1, &sphere_normals_texture);
	glDeleteTextures(1, &noiseTexture);
	glDeleteBuffers(static_cast<GLsizei>(ubos.size()), ubos.data());
	glDeleteQueries(static_cast<GLsizei>(elapsed_time_queries.size()), elapsed_time_queries.data());
	glDeleteSamplers(static_cast<GLsizei>(samplers.size()), samplers.data());
	glDeleteFramebuffers(static_cast<GLsizei>(fbos.size()), fbos.data());
	glDeleteTextures(static_cast<GLsizei>(textures.size()), textures.data());

	glDeleteProgram(resolve_deferred_shader);
	resolve_deferred_shader = 0u;
	glDeleteProgram(direct_lighting_shader);
	direct_lighting_shader = 0u;
	glDeleteProgram(fill_gbuffer_shader);
	fill_gbuffer_shader = 0u;
	glDeleteProgram(fallback_shader);
	fallback_shader = 0u;
	
	// Add new shaders to cleanup here
	glDeleteProgram(ssao_shader);
	ssao_shader = 0u;
	glDeleteProgram(ssao_blur_shader);
	ssao_blur_shader = 0u;
}

int main()
{
	std::setlocale(LC_ALL, "");

	Bonobo framework;

	try {
		edan35::Assignment2 assignment2(framework.GetWindowManager());
		assignment2.run();
	} catch (std::runtime_error const& e) {
		LogError(e.what());
	}
}

namespace
{
Textures createTextures(GLsizei framebuffer_width, GLsizei framebuffer_height)
{
	Textures textures;
	glGenTextures(static_cast<GLsizei>(textures.size()), textures.data());

	glBindTexture(GL_TEXTURE_2D, textures[toU(Texture::DepthBuffer)]);
	glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH24_STENCIL8, framebuffer_width, framebuffer_height, 0, GL_DEPTH_COMPONENT, GL_FLOAT, nullptr);
	utils::opengl::debug::nameObject(GL_TEXTURE, textures[toU(Texture::DepthBuffer)], "Depth buffer");

	glBindTexture(GL_TEXTURE_2D, textures[toU(Texture::GBufferDiffuse)]);
	glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, framebuffer_width, framebuffer_height, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
	utils::opengl::debug::nameObject(GL_TEXTURE, textures[toU(Texture::GBufferDiffuse)], "GBuffer diffuse");

	glBindTexture(GL_TEXTURE_2D, textures[toU(Texture::GBufferSpecular)]);
	glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, framebuffer_width, framebuffer_height, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
	utils::opengl::debug::nameObject(GL_TEXTURE, textures[toU(Texture::GBufferSpecular)], "GBuffer specular");

	glBindTexture(GL_TEXTURE_2D, textures[toU(Texture::GBufferWorldSpaceNormal)]);
	glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, framebuffer_width, framebuffer_height, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
	utils::opengl::debug::nameObject(GL_TEXTURE, textures[toU(Texture::GBufferWorldSpaceNormal)], "GBuffer normals");

	glBindTexture(GL_TEXTURE_2D, textures[toU(Texture::PointLight0)]);
	glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, framebuffer_width, framebuffer_height, 0, GL_RGBA, GL_FLOAT, nullptr);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
	utils::opengl::debug::nameObject(GL_TEXTURE, textures[toU(Texture::PointLight0)], "Point light 0 contribution");

	glBindTexture(GL_TEXTURE_2D, textures[toU(Texture::PointLight1)]);
	glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, framebuffer_width, framebuffer_height, 0, GL_RGBA, GL_FLOAT, nullptr);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
	utils::opengl::debug::nameObject(GL_TEXTURE, textures[toU(Texture::PointLight1)], "Point light 1 contribution");

	glBindTexture(GL_TEXTURE_2D, textures[toU(Texture::Result)]);
	glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, framebuffer_width, framebuffer_height, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
	utils::opengl::debug::nameObject(GL_TEXTURE, textures[toU(Texture::Result)], "Final result");
	
	// Configure gPosition texture
	glBindTexture(GL_TEXTURE_2D, textures[toU(Texture::GBufferPosition)]);
	glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, framebuffer_width, framebuffer_height, 0, GL_RGBA, GL_FLOAT, nullptr);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
	utils::opengl::debug::nameObject(GL_TEXTURE, textures[toU(Texture::GBufferPosition)], "G buffer position");
	
	// Configure ssaoColorBUffer texture
	glBindTexture(GL_TEXTURE_2D, textures[toU(Texture::ssaoColorBuffer)]);
	glTexImage2D(GL_TEXTURE_2D, 0, GL_R16F, framebuffer_width, framebuffer_height, 0, GL_RED, GL_FLOAT, nullptr);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
	utils::opengl::debug::nameObject(GL_TEXTURE, textures[toU(Texture::ssaoColorBuffer)], "SSAO color buffer");
	
	// More texture definitions can come here:
	
	// Configure ssaoBlurColorBuffer texture
	glBindTexture(GL_TEXTURE_2D, textures[toU(Texture::ssaoBlurColorBuffer)]);
	glTexImage2D(GL_TEXTURE_2D, 0, GL_R16F, framebuffer_width, framebuffer_height, 0, GL_RED, GL_FLOAT, nullptr);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
	utils::opengl::debug::nameObject(GL_TEXTURE, textures[toU(Texture::ssaoBlurColorBuffer)], "SSAO blurred color buffer");
	
	// Configue directional lighitng texture
	glBindTexture(GL_TEXTURE_2D, textures[toU(Texture::ssdoDirectLighting)]);
	glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, framebuffer_width, framebuffer_height, 0, GL_RGBA, GL_FLOAT, nullptr);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
	utils::opengl::debug::nameObject(GL_TEXTURE, textures[toU(Texture::ssdoDirectLighting)], "Direct lighting contribution");
	
	// Configure indirect bouncing texture
	glBindTexture(GL_TEXTURE_2D, textures[toU(Texture::ssdoIndirectBounces)]);
	glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, framebuffer_width, framebuffer_height, 0, GL_RGBA, GL_FLOAT, nullptr);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
	utils::opengl::debug::nameObject(GL_TEXTURE, textures[toU(Texture::ssdoIndirectBounces)], "Indirect lighting contribution");
	
	// Configue directional lighitng blur texture
	glBindTexture(GL_TEXTURE_2D, textures[toU(Texture::ssdoBlurDirectLighting)]);
	glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, framebuffer_width, framebuffer_height, 0, GL_RGBA, GL_FLOAT, nullptr);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
	utils::opengl::debug::nameObject(GL_TEXTURE, textures[toU(Texture::ssdoBlurDirectLighting)], "Blurred Direct lighting contribution");
	
	// Configue indirect bounce blur texture
	glBindTexture(GL_TEXTURE_2D, textures[toU(Texture::ssdoBlurIndirectBounces)]);
	glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, framebuffer_width, framebuffer_height, 0, GL_RGBA, GL_FLOAT, nullptr);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
	utils::opengl::debug::nameObject(GL_TEXTURE, textures[toU(Texture::ssdoBlurIndirectBounces)], "Blurred indirect lighting contribution");

	glBindTexture(GL_TEXTURE_2D, 0u);
	return textures;
}

Samplers createSamplers()
{
	Samplers samplers;
	glGenSamplers(static_cast<GLsizei>(samplers.size()), samplers.data());

	// For sampling 2-D textures without interpolation.
	glSamplerParameteri(samplers[toU(Sampler::Nearest)], GL_TEXTURE_MIN_FILTER, GL_NEAREST);
	glSamplerParameteri(samplers[toU(Sampler::Nearest)], GL_TEXTURE_MAG_FILTER, GL_NEAREST);
	utils::opengl::debug::nameObject(GL_SAMPLER, samplers[toU(Sampler::Nearest)], "Nearest");

	// For sampling 2-D textures without mipmaps.
	glSamplerParameteri(samplers[toU(Sampler::Linear)], GL_TEXTURE_MIN_FILTER, GL_LINEAR);
	glSamplerParameteri(samplers[toU(Sampler::Linear)], GL_TEXTURE_MAG_FILTER, GL_LINEAR);
	utils::opengl::debug::nameObject(GL_SAMPLER, samplers[toU(Sampler::Linear)], "Linear");

	// For sampling 2-D textures with mipmaps.
	glSamplerParameteri(samplers[toU(Sampler::Mipmaps)], GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
	glSamplerParameteri(samplers[toU(Sampler::Mipmaps)], GL_TEXTURE_MAG_FILTER, GL_LINEAR);
	utils::opengl::debug::nameObject(GL_SAMPLER, samplers[toU(Sampler::Mipmaps)], "Mimaps");

	return samplers;
}

FBOs createFramebufferObjects(Textures const& textures)
{
	auto const validate_fbo = [](std::string const& fbo_name){
		auto const status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
		if (status == GL_FRAMEBUFFER_COMPLETE)
			return;

		LogError("Framebuffer \"%s\" is not complete: check the logs for additional information.", fbo_name.data());
	};

	FBOs fbos;
	glGenFramebuffers(static_cast<GLsizei>(fbos.size()), fbos.data());

	glBindFramebuffer(GL_FRAMEBUFFER, fbos[toU(FBO::GBuffer)]);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[toU(Texture::GBufferDiffuse)], 0);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, textures[toU(Texture::GBufferSpecular)], 0);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT2, GL_TEXTURE_2D, textures[toU(Texture::GBufferWorldSpaceNormal)], 0);
	// Add position texture to gbuffer FBO as color attachment 3
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT3, GL_TEXTURE_2D, textures[toU(Texture::GBufferPosition)], 0);
	
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, textures[toU(Texture::DepthBuffer)], 0);
	glReadBuffer(GL_NONE); // Disable reading back from the colour attachments, as unnecessary in this assignment.
	
	// Configure the mapping from fragment shader outputs to colour attachments.
	std::array<GLenum, 4> const gbuffer_draws = {
		GL_COLOR_ATTACHMENT0, // The fragment shader output at location 0 will be written to colour attachment 0 (i.e. the diffuse texture).
		GL_COLOR_ATTACHMENT1, // The fragment shader output at location 1 will be written to colour attachment 1 (i.e. the specular texture).
		GL_COLOR_ATTACHMENT2,  // The fragment shader output at location 2 will be written to colour attachment 2 (i.e. the normal texture).
		GL_COLOR_ATTACHMENT3 // Our new position texture is now at location 3 and is available in the fragment shader
	};
	glDrawBuffers(static_cast<GLsizei>(gbuffer_draws.size()), gbuffer_draws.data());
	validate_fbo("GBuffer");
	utils::opengl::debug::nameObject(GL_FRAMEBUFFER, fbos[toU(FBO::GBuffer)], "GBuffer");

	glBindFramebuffer(GL_FRAMEBUFFER, fbos[toU(FBO::LightAccumulation)]);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[toU(Texture::PointLight0)], 0);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, textures[toU(Texture::PointLight1)], 0);
	glReadBuffer(GL_NONE); // Disable reading back from the colour attachments.
	// Configure the mapping from fragment shader outputs to colour attachments.
	std::array<GLenum, 2> const light_accumulation_draws = {
		GL_COLOR_ATTACHMENT0, // Point light 0 unoccluded contribution
		GL_COLOR_ATTACHMENT1  // Point light 1 unoccluded contribution
	};
	glDrawBuffers(static_cast<GLsizei>(light_accumulation_draws.size()), light_accumulation_draws.data());
	validate_fbo("Light accumulation");
	utils::opengl::debug::nameObject(GL_FRAMEBUFFER, fbos[toU(FBO::LightAccumulation)], "Direct point lighting");

	glBindFramebuffer(GL_FRAMEBUFFER, fbos[toU(FBO::Resolve)]);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[toU(Texture::Result)], 0);
	glReadBuffer(GL_COLOR_ATTACHMENT0); // Colour attachment result 0 (i.e. the rendering result texture) will be blitted to the screen.
	glDrawBuffer(GL_COLOR_ATTACHMENT0); // The fragment shader output at location 0 will be written to colour attachment 0 (i.e. the rendering result texture).
	validate_fbo("Resolve");
	utils::opengl::debug::nameObject(GL_FRAMEBUFFER, fbos[toU(FBO::Resolve)], "Resolve");

	glBindFramebuffer(GL_FRAMEBUFFER, fbos[toU(FBO::FinalWithDepth)]);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[toU(Texture::Result)], 0);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, textures[toU(Texture::DepthBuffer)], 0);
	glReadBuffer(GL_NONE); // Disable reading back from the colour attachments, as unnecessary in this assignment.
	glDrawBuffer(GL_COLOR_ATTACHMENT0); // The fragment shader output at location 0 will be written to colour attachment 0 (i.e. the rendering result texture).
	validate_fbo("Final with depth");
	utils::opengl::debug::nameObject(GL_FRAMEBUFFER, fbos[toU(FBO::FinalWithDepth)], "Cone wireframe");
	
	// SSAO framebuffer object definition
	glBindFramebuffer(GL_FRAMEBUFFER, fbos[toU(FBO::ssaoFBO)]);
	// Bind the ssaoColorBuffer texture to color attachment 0
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[toU(Texture::ssaoColorBuffer)], 0);
	// Bind the direct and indirect lighting textures for SSDO
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, textures[toU(Texture::ssdoDirectLighting)], 0);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT2, GL_TEXTURE_2D, textures[toU(Texture::ssdoIndirectBounces)], 0);
	glReadBuffer(GL_NONE);
	
	// Configure the mapping from fragment shader outputs to colour attachments.
	std::array<GLenum, 3> const ssaoBuffer_draws = {
		GL_COLOR_ATTACHMENT0,
		GL_COLOR_ATTACHMENT1,
		GL_COLOR_ATTACHMENT2
	};
	glDrawBuffers(static_cast<GLsizei>(ssaoBuffer_draws.size()), ssaoBuffer_draws.data());
	validate_fbo("SSAO");
	utils::opengl::debug::nameObject(GL_FRAMEBUFFER, fbos[toU(FBO::ssaoFBO)], "SSAO");
	
	// Other new FBO's can be defined here:
	
	// SSAO blur framebuffer
	glBindFramebuffer(GL_FRAMEBUFFER, fbos[toU(FBO::ssaoBlurFBO)]);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[toU(Texture::ssaoBlurColorBuffer)], 0);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, textures[toU(Texture::ssdoBlurDirectLighting)], 0);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT2, GL_TEXTURE_2D, textures[toU(Texture::ssdoBlurIndirectBounces)], 0);
	glReadBuffer(GL_NONE);
	// Configure the mapping from fragment shader outputs to colour attachments.
	std::array<GLenum, 3> const ssaoBlurBuffer_draws = {
		GL_COLOR_ATTACHMENT0,
		GL_COLOR_ATTACHMENT1,
		GL_COLOR_ATTACHMENT2
	};
	glDrawBuffers(static_cast<GLsizei>(ssaoBlurBuffer_draws.size()), ssaoBlurBuffer_draws.data());
	validate_fbo("SSAO Blur");
	utils::opengl::debug::nameObject(GL_FRAMEBUFFER, fbos[toU(FBO::ssaoBlurFBO)], "SSAO Blur");
	

	glBindFramebuffer(GL_FRAMEBUFFER, 0u);
	return fbos;
}

ElapsedTimeQueries createElapsedTimeQueries()
{
	ElapsedTimeQueries queries;
	glGenQueries(static_cast<GLsizei>(queries.size()), queries.data());

	if (utils::opengl::debug::isSupported())
	{
		// Queries (like any other OpenGL object) need to have been used at least
		// once to ensure their resources have been allocated so we can call
		// `glObjectLabel()` on them.
		auto const register_query = [](GLuint const query) {
			glBeginQuery(GL_TIME_ELAPSED, query);
			glEndQuery(GL_TIME_ELAPSED);
		};

		register_query(queries[toU(ElapsedTimeQuery::GbufferGeneration)]);
		utils::opengl::debug::nameObject(GL_QUERY, queries[toU(ElapsedTimeQuery::GbufferGeneration)], "GBuffer generation");

		register_query(queries[toU(ElapsedTimeQuery::DirectLighting)]);
		utils::opengl::debug::nameObject(GL_QUERY, queries[toU(ElapsedTimeQuery::DirectLighting)], "Direct point lighting");

		register_query(queries[toU(ElapsedTimeQuery::SSAO)]);
		utils::opengl::debug::nameObject(GL_QUERY, queries[toU(ElapsedTimeQuery::SSAO)], "SSAO + Blur");

		register_query(queries[toU(ElapsedTimeQuery::Resolve)]);
		utils::opengl::debug::nameObject(GL_QUERY, queries[toU(ElapsedTimeQuery::Resolve)], "Resolve");

		register_query(queries[toU(ElapsedTimeQuery::GUI)]);
		utils::opengl::debug::nameObject(GL_QUERY, queries[toU(ElapsedTimeQuery::GUI)], "GUI");

		register_query(queries[toU(ElapsedTimeQuery::CopyToFramebuffer)]);
		utils::opengl::debug::nameObject(GL_QUERY, queries[toU(ElapsedTimeQuery::CopyToFramebuffer)], "Copy to framebuffer");
	}

	return queries;
}

UBOs createUniformBufferObjects()
{
	UBOs ubos;
	glGenBuffers(static_cast<GLsizei>(ubos.size()), ubos.data());

	glBindBuffer(GL_UNIFORM_BUFFER, ubos[toU(UBO::CameraViewProjTransforms)]);
	glBufferData(GL_UNIFORM_BUFFER, sizeof(ViewProjTransforms), nullptr, GL_STREAM_DRAW);
	glBindBufferBase(GL_UNIFORM_BUFFER, toU(UBO::CameraViewProjTransforms), ubos[toU(UBO::CameraViewProjTransforms)]);
	utils::opengl::debug::nameObject(GL_BUFFER, ubos[toU(UBO::CameraViewProjTransforms)], "Camera view-projection transforms");

	glBindBuffer(GL_UNIFORM_BUFFER, 0u);
	return ubos;
}

void fillGBufferShaderLocations(GLuint gbuffer_shader, GBufferShaderLocations& locations)
{
	locations.ubo_CameraViewProjTransforms = glGetUniformBlockIndex(gbuffer_shader, "CameraViewProjTransforms");
	locations.vertex_model_to_world = glGetUniformLocation(gbuffer_shader, "vertex_model_to_world");
	locations.normal_model_to_world = glGetUniformLocation(gbuffer_shader, "normal_model_to_world");
	locations.diffuse_texture = glGetUniformLocation(gbuffer_shader, "diffuse_texture");
	locations.specular_texture = glGetUniformLocation(gbuffer_shader, "specular_texture");
	locations.normals_texture = glGetUniformLocation(gbuffer_shader, "normals_texture");
	locations.opacity_texture = glGetUniformLocation(gbuffer_shader, "opacity_texture");
	locations.has_diffuse_texture = glGetUniformLocation(gbuffer_shader, "has_diffuse_texture");
	locations.has_specular_texture = glGetUniformLocation(gbuffer_shader, "has_specular_texture");
	locations.has_normals_texture = glGetUniformLocation(gbuffer_shader, "has_normals_texture");
	locations.has_opacity_texture = glGetUniformLocation(gbuffer_shader, "has_opacity_texture");

	glUniformBlockBinding(gbuffer_shader, locations.ubo_CameraViewProjTransforms, toU(UBO::CameraViewProjTransforms));

}

void fillDirectLightingShaderLocations(GLuint direct_lighting_shader, DirectLightingShaderLocations& locations)
{
	locations.gPosition = glGetUniformLocation(direct_lighting_shader, "gPosition");
	locations.gNormal = glGetUniformLocation(direct_lighting_shader, "gNormal");
	locations.light_positions = glGetUniformLocation(direct_lighting_shader, "light_positions[0]");
	locations.light_colors = glGetUniformLocation(direct_lighting_shader, "light_colors[0]");
	locations.light_intensities = glGetUniformLocation(direct_lighting_shader, "light_intensities[0]");
}

// Define the fill ssao shader function
void fillSSAOShaderLocations(GLuint ssao_shader, SSAOShaderLocations& locations)
{
	locations.GBufferPosition = glGetUniformLocation(ssao_shader, "gPosition");
	locations.GBufferWorldSpaceNormal = glGetUniformLocation(ssao_shader, "gNormal");
	locations.NoiseTexture = glGetUniformLocation(ssao_shader, "texNoise");
	locations.samples = glGetUniformLocation(ssao_shader, "samples[0]");
	locations.projection = glGetUniformLocation(ssao_shader, "projection");
	locations.noiseScale = glGetUniformLocation(ssao_shader, "noiseScale");
	locations.GBufferDiffuse = glGetUniformLocation(ssao_shader, "gDiffuse");
	locations.direct_light_position_1 = glGetUniformLocation(ssao_shader, "direct_light_position_1");
	locations.direct_light_position_2 = glGetUniformLocation(ssao_shader, "direct_light_position_2");
	locations.direct_light_texture_1 = glGetUniformLocation(ssao_shader, "direct_light_texture_1");
	locations.direct_light_texture_2 = glGetUniformLocation(ssao_shader, "direct_light_texture_2");
	locations.kernelSize = glGetUniformLocation(ssao_shader, "kernelSize");
	locations.ssao_radius = glGetUniformLocation(ssao_shader, "radius");
	locations.ssao_bias = glGetUniformLocation(ssao_shader, "bias");
	locations.ssao_strength = glGetUniformLocation(ssao_shader, "ao_strength");
	locations.do_bias = glGetUniformLocation(ssao_shader, "do_bias");
	locations.do_steps = glGetUniformLocation(ssao_shader, "do_steps");
	locations.do_max_dist = glGetUniformLocation(ssao_shader, "do_max_dist");
	locations.do_normal_offset = glGetUniformLocation(ssao_shader, "do_normal_offset");
	locations.bounce_strength = glGetUniformLocation(ssao_shader, "bounce_strength");
	locations.do_falloff_start = glGetUniformLocation(ssao_shader, "do_falloff_start");
}

// Other shader fills can be defined here:

// Define the fill ssao blur shader function
void fillSSAOBlurShaderLocations(GLuint ssao_blur_shader, SSAOBlurShaderLocations& locations)
{
	locations.ssaoTexture = glGetUniformLocation(ssao_blur_shader, "ssao_texture");
	locations.ssdo_texture = glGetUniformLocation(ssao_blur_shader, "ssdo_texture");
	locations.color_bleeding_texture = glGetUniformLocation(ssao_blur_shader, "color_bleeding_texture");
}

// Define the fill resolve shader function
void fillResolveShaderLocations(GLuint resolve_shader, ResolveShaderLocations& locations)
{
	locations.toggle_ssao = glGetUniformLocation(resolve_shader, "toggle_ssao");
	locations.toggle_ssdo = glGetUniformLocation(resolve_shader, "toggle_ssdo");
	locations.toggle_bounces = glGetUniformLocation(resolve_shader, "toggle_bounces");
	locations.toggle_direct_lighting = glGetUniformLocation(resolve_shader, "toggle_direct_lighting");
	locations.ambient_strength = glGetUniformLocation(resolve_shader, "ambient_strength");
}
} // namespace
