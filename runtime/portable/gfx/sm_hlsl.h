/*
 * Direct3D 9 shader bytecode (vs/ps 2.0, 2.x, 3.0) to HLSL for Shader
 * Model 5.0, compiled at run time with D3DCompile (d3dcompiler_47.dll) as
 * vs_5_0 or ps_5_0, entry point "main". The same bytecode serves the
 * Direct3D 11 and Direct3D 12 back ends. Parsing and the D3D9 rules are
 * sm_glsl.c's; only the output language and the interface differ.
 *
 * The types (SmInfo, SmOpts, SmAux, SmDecl, the usages) are sm_msl.h's and
 * mean the same here. A back end fills SmOpts and SmAux exactly as the
 * Metal and Vulkan back ends do. Function names differ, so every
 * translator can link into one program.
 *
 * Constant buffers (the same bytes as Vulkan's uniform buffers):
 *   b0  vertex stage: struct sm_hlsl_vs_consts, 4416 bytes. 256 float4
 *       (c#), 16 int4 (i#), 16 uint (b#, nonzero is true).
 *   b1  pixel stage: struct sm_hlsl_ps_consts, 3904 bytes. 224 float4,
 *       16 int4, 16 uint.
 *   b2  both stages: SmAux as it is, 224 bytes.
 *
 * Textures and samplers, each stage in its own register space:
 *   pixel s# (0-15)   t# and s# of the pixel stage
 *   vertex s# (0-3)   t# and s# of the vertex stage
 *                     (D3DVERTEXTEXTURESAMPLER0-3; D3D11 has only 16
 *                     sampler slots, so they cannot move up to 16)
 * Only the samplers a shader declares (SmInfo.sampler) are in its source.
 * A 2D sampler is Texture2D, a cube TextureCube, a volume Texture3D. A 2D
 * sampler in SmOpts.shadow_mask is a Texture2D<float> on the depth format
 * and a SamplerComparisonState with D3D11_COMPARISON_LESS_EQUAL. One in
 * SmOpts.depth_mask is read for its values, red replicated to all four.
 * The shader adds D3DSAMP_MIPMAPLODBIAS itself (SmAux.lod_bias), so every
 * sampler state has MipLODBias 0. D3D12 root signatures need one table per
 * shader visibility, because both stages use t0 and s0.
 *
 * Vertex inputs: v# is the input element named sm_hlsl_semantic(usage)
 * with SemanticIndex = the usage index it was declared with (SmInfo.in).
 * The type is float4, or int4 / uint4 for SmOpts.attr_int 1 / 2 (a *_SINT
 * or *_UINT format), or one uint (DXGI_FORMAT_R32_UINT) for 3 (UDEC3) and
 * 4 (DEC3N), unpacked in the shader. D3DCOLOR is DXGI_FORMAT_B8G8R8A8_UNORM.
 *
 * Varyings: one float4 per D3D9 semantic, at a fixed slot
 * sm_hlsl_location(usage, index), the same table as sm_glsl_location().
 * D3D11 links the stages by register as well as by semantic, so the
 * register of a semantic must not depend on what else a shader uses. Both
 * stages therefore declare SV_Position first, then every slot from 0 up to
 * the last one they use, in slot order; a vertex shader writes 0 to the
 * slots it has no value for. A pair links when the vertex shader's
 * sm_hlsl_last_location() is not below the pixel shader's. Setting
 * SmOpts.vs_extra to what the pixel shader reads and the vertex shader
 * does not write, as on Metal and Vulkan, always gives that; those slots
 * read 0. The semantics are TEXCOORD#,
 * COLOR#, FOG, NORMAL#, TANGENT, BINORMAL, POSITION1-2, BLENDWEIGHT,
 * BLENDINDICES and DEPTH. A vertex shader then has its SV_ClipDistance0
 * and SV_ClipDistance1 (float3 each). D3D11 allows 32 output registers,
 * so a vertex shader using the last slot (DEPTH0) with clip planes on
 * does not compile.
 *
 * Pixel outputs: oC# is SV_Target#, oDepth SV_Depth. vFace is
 * SV_IsFrontFace.
 *
 * Positions:
 * - D3D11 and D3D12 clip space is D3D9's: y up, z from 0 to 1. Nothing is
 *   negated. The viewport is D3D9's (top-left origin, positive height).
 * - Pixel centres: D3D9 puts them on integer coordinates, D3D10 and later
 *   on half-integers. The vertex shader moves x and y by
 *   SmAux.half_pixel * w, so the host fills half_pixel as on Metal
 *   (1/width, -1/height of the viewport). vPos subtracts the half pixel
 *   back and applies SmAux.rscale, so it gives D3D9's window coordinates.
 * - Winding is D3D9's: FrontCounterClockwise FALSE. D3DCULL_CW culls
 *   D3D11_CULL_FRONT, D3DCULL_CCW culls D3D11_CULL_BACK.
 *
 * D3D11 has no point size: PSIZE is dropped and points are one pixel.
 * D3D9 reads channels a texture format lacks as 1, D3D11 as 0 (R16F,
 * G16R16, V8U8 and the like): SmOpts.tex_one names them per sampler, and
 * every sample but a depth comparison sets them to 1.
 * sRGB and blending are not in the shaders: a sampler with
 * D3DSAMP_SRGBTEXTURE reads through an _SRGB view. The alpha test uses
 * SmOpts.alpha_func and SmAux.alpha_ref.
 *
 * User clip planes write six SV_ClipDistance values, each on when its bit
 * of SmAux.clip_on is set. Compile with SM_HLSL_NO_CLIP defined to leave
 * them out.
 *
 * D3D9 drivers multiply with 0 * anything = 0, infinity and NaN included.
 * The shaders do the same in mul, mad, lrp, dp2add, dp3, dp4, the matrix
 * ops, crs, dst, nrm and pow, which nearly doubles the instruction count.
 * Compile with SM_HLSL_IEEE_MUL defined for plain IEEE products.
 */
#pragma once

#include <stddef.h>
#include <stdint.h>

#include "sm_msl.h"

#define SM_HLSL_ENTRY "main"
#define SM_HLSL_CB_VS 0
#define SM_HLSL_CB_PS 1
#define SM_HLSL_CB_AUX 2
#define SM_HLSL_VARYINGS 30 /* slots sm_hlsl_location returns: 0 to 29 */

/* The constant buffers as C structures (HLSL packing makes these exact). */
struct sm_hlsl_vs_consts {
	float c[256][4];
	int32_t i[16][4];
	uint32_t b[16];
};

struct sm_hlsl_ps_consts {
	float c[224][4];
	int32_t i[16][4];
	uint32_t b[16];
};

/* The slot of a varying, or -1 (POSITION0 and PSIZE are not varyings). */
int sm_hlsl_location(unsigned int usage, unsigned int index);
/* "TEXCOORD": the semantic name of a D3DDECLUSAGE, for input elements. */
const char *sm_hlsl_semantic(unsigned int usage);
/*
 * The last varying slot a translated shader declares: for a vertex shader
 * what it writes and opts->vs_extra (opts may be NULL), for a pixel shader
 * what it reads. -1 for none.
 */
int sm_hlsl_last_location(const SmInfo *info, const SmOpts *opts);
/* As sm_info: parses the declarations; 0 if the tokens are not a shader. */
int sm_hlsl_info(const uint32_t *tokens, size_t ntokens, SmInfo *info);
/*
 * The whole translation into out (NUL-terminated). Returns the length, or
 * 0 with a reason in err. info->pixel says the target (ps_5_0 or vs_5_0).
 * Callers serialise translations.
 */
size_t sm_hlsl_translate(const uint32_t *tokens, size_t ntokens,
			 const SmOpts *opts, SmInfo *info, char *out,
			 size_t cap, char *err, size_t errcap);
