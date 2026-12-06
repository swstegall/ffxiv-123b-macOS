/*
 * Runs small hand-written D3D9 shaders through the HLSL translator
 * (runtime/portable/gfx/sm_hlsl.c) on Direct3D 11's software rasteriser
 * (WARP) and checks the numbers against D3D9's rules: rcp and rsq of 0,
 * log and exp, lit, sincos, cmp on -0, pow, nrm, mova rounding, loop with
 * aL, 0 * inf in mul, mad and dp3, and channels a texture format lacks.
 * Windows only.
 *
 *   build/sm_hlsl_exec
 *
 * Each case draws one point into a 1x1 float target and reads back the
 * colour. Prints each failure, then the counts.
 */
#define COBJMACROS
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3d11.h>
#include <d3dcompiler.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#include "sm_hlsl.h"

/* register types and opcodes, as in sm_hlsl.c */
enum {
	T_TEMP = 0,
	T_INPUT = 1,
	T_CONST = 2,
	T_ADDR = 3,
	T_OUTPUT = 6,
	T_CONSTINT = 7
};
enum { T_COLOROUT = 8, T_SAMPLER = 10, T_LOOPREG = 15 };
enum {
	O_MOV = 1,
	O_RCP = 6,
	O_RSQ = 7,
	O_EXP = 14,
	O_LOG = 15,
	O_LIT = 16,
	O_ADD = 2,
	O_MAD = 4,
	O_MUL = 5,
	O_DP3 = 8,
	O_LOOP = 27,
	O_ENDLOOP = 29,
	O_DCL = 31,
	O_POW = 32,
	O_NRM = 36,
	O_SINCOS = 37,
	O_MOVA = 46,
	O_DEFI = 48,
	O_TEX = 66,
	O_CMP = 88,
};

#define XYZW 0xE4

struct prog {
	uint32_t t[256];
	unsigned int n;
};

static uint32_t rtype(unsigned int type)
{
	return ((type & 7u) << 28) | ((type & 0x18u) << 8);
}

static uint32_t dst(unsigned int type, unsigned int reg, unsigned int mask)
{
	return 0x80000000u | rtype(type) | reg | (mask << 16);
}

static uint32_t src(unsigned int type, unsigned int reg, unsigned int swz,
		    unsigned int mod)
{
	return 0x80000000u | rtype(type) | reg | (swz << 16) | (mod << 24);
}

static void put(struct prog *p, unsigned int op, unsigned int n, ...)
{
	va_list ap;
	unsigned int i;

	p->t[p->n++] = op | (n << 24);
	va_start(ap, n);
	for (i = 0; i < n; ++i)
		p->t[p->n++] = va_arg(ap, uint32_t);
	va_end(ap);
}

static void dcl(struct prog *p, unsigned int usage, unsigned int index,
		uint32_t d)
{
	put(p, O_DCL, 2, 0x80000000u | usage | (index << 16), d);
}

static void dcl_sampler(struct prog *p, unsigned int s, unsigned int kind)
{
	put(p, O_DCL, 2, 0x80000000u | (kind << 27), dst(T_SAMPLER, s, 15));
}

static void begin(struct prog *p, int pixel)
{
	p->n = 0;
	p->t[p->n++] = pixel ? 0xFFFF0300u : 0xFFFE0300u;
}

static void finish(struct prog *p)
{
	p->t[p->n++] = 0x0000FFFFu;
}

/* The vertex shader most cases use: position through, c0 to TEXCOORD0. */
static void plain_vs(struct prog *p)
{
	begin(p, 0);
	dcl(p, SM_POSITION, 0, dst(T_INPUT, 0, 15));
	dcl(p, SM_POSITION, 0, dst(T_OUTPUT, 0, 15));
	dcl(p, SM_TEXCOORD, 0, dst(T_OUTPUT, 1, 15));
	put(p, O_MOV, 2, dst(T_OUTPUT, 0, 15), src(T_INPUT, 0, XYZW, 0));
	put(p, O_MOV, 2, dst(T_OUTPUT, 1, 15), src(T_CONST, 0, XYZW, 0));
	finish(p);
}

static struct ID3D11Device *device;
static ID3D11DeviceContext *dc;
static ID3D11Texture2D *target, *staging;
static ID3D11RenderTargetView *rtv;
static ID3D11Buffer *vbuf, *cbs[3];
static unsigned int g_pass, g_fail;

static int setup(void)
{
	D3D11_TEXTURE2D_DESC td = { 1,
				    1,
				    1,
				    1,
				    DXGI_FORMAT_R32G32B32A32_FLOAT,
				    { 1, 0 },
				    D3D11_USAGE_DEFAULT,
				    D3D11_BIND_RENDER_TARGET };
	static const float vert[4] = { 0, 0, 0.5f, 1 };
	D3D11_BUFFER_DESC bd = { sizeof(vert), D3D11_USAGE_DEFAULT,
				 D3D11_BIND_VERTEX_BUFFER };
	D3D11_SUBRESOURCE_DATA init = { vert };
	static const unsigned int sizes[3] = { 4416, 3904, 224 };
	D3D11_VIEWPORT vp = { 0, 0, 1, 1, 0, 1 };
	unsigned int i;

	if (FAILED(D3D11CreateDevice(NULL, D3D_DRIVER_TYPE_WARP, NULL, 0, NULL,
				     0, D3D11_SDK_VERSION, &device, NULL, &dc)))
		return 0;
	ID3D11Device_CreateTexture2D(device, &td, NULL, &target);
	ID3D11Device_CreateRenderTargetView(device, (ID3D11Resource *)target,
					    NULL, &rtv);
	td.Usage = D3D11_USAGE_STAGING;
	td.BindFlags = 0;
	td.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
	ID3D11Device_CreateTexture2D(device, &td, NULL, &staging);
	ID3D11Device_CreateBuffer(device, &bd, &init, &vbuf);
	for (i = 0; i < 3; ++i) {
		D3D11_BUFFER_DESC cd = { sizes[i], D3D11_USAGE_DEFAULT,
					 D3D11_BIND_CONSTANT_BUFFER };

		ID3D11Device_CreateBuffer(device, &cd, NULL, &cbs[i]);
	}
	ID3D11DeviceContext_RSSetViewports(dc, 1, &vp);
	ID3D11DeviceContext_OMSetRenderTargets(dc, 1, &rtv, NULL);
	ID3D11DeviceContext_IASetPrimitiveTopology(
		dc, D3D11_PRIMITIVE_TOPOLOGY_POINTLIST);
	return 1;
}

static ID3DBlob *build(const struct prog *p, const SmOpts *o, int *pixel)
{
	static char src[1 << 18];
	char err[256];
	SmInfo info;
	ID3DBlob *code = NULL, *log = NULL;
	size_t n = sm_hlsl_translate(p->t, p->n, o, &info, src, sizeof(src),
				     err, sizeof(err));

	if (!n) {
		printf("translation: %s\n", err);
		return NULL;
	}
	*pixel = info.pixel;
	if (FAILED(D3DCompile(src, n, NULL, NULL, NULL, SM_HLSL_ENTRY,
			      info.pixel ? "ps_5_0" : "vs_5_0",
			      D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &code,
			      &log))) {
		printf("compile: %s\n%s\n",
		       log ? (char *)ID3D10Blob_GetBufferPointer(log) : "",
		       src);
		code = NULL;
	}
	if (log)
		ID3D10Blob_Release(log);
	return code;
}

/* Draws with vertex shader vs and pixel shader ps; out gets the colour. */
static int draw(const struct prog *vs, const struct prog *ps, const SmOpts *pso,
		const struct sm_hlsl_vs_consts *vc,
		const struct sm_hlsl_ps_consts *pc,
		ID3D11ShaderResourceView *srv, float out[4])
{
	static const D3D11_INPUT_ELEMENT_DESC el = {
		"POSITION", 0, DXGI_FORMAT_R32G32B32A32_FLOAT,
		0,	    0, D3D11_INPUT_PER_VERTEX_DATA,
		0
	};
	static SmAux aux; /* no half-pixel shift for a 1x1 target */
	ID3DBlob *vb, *pb;
	ID3D11VertexShader *v = NULL;
	ID3D11PixelShader *p = NULL;
	ID3D11InputLayout *il = NULL;
	ID3D11SamplerState *smp = NULL;
	D3D11_SAMPLER_DESC sd = { D3D11_FILTER_MIN_MAG_MIP_POINT,
				  D3D11_TEXTURE_ADDRESS_CLAMP,
				  D3D11_TEXTURE_ADDRESS_CLAMP,
				  D3D11_TEXTURE_ADDRESS_CLAMP,
				  0,
				  1,
				  D3D11_COMPARISON_NEVER,
				  { 0 },
				  0,
				  D3D11_FLOAT32_MAX };
	D3D11_MAPPED_SUBRESOURCE m;
	unsigned int stride = 16, off = 0;
	static const float clear[4] = { -7, -7, -7, -7 };
	int pixel, ok = 0;

	aux.rscale[0] = aux.rscale[1] = 1;
	vb = build(vs, NULL, &pixel);
	pb = build(ps, pso, &pixel);
	if (!vb || !pb)
		goto out;
	ID3D11Device_CreateVertexShader(device, ID3D10Blob_GetBufferPointer(vb),
					ID3D10Blob_GetBufferSize(vb), NULL, &v);
	ID3D11Device_CreatePixelShader(device, ID3D10Blob_GetBufferPointer(pb),
				       ID3D10Blob_GetBufferSize(pb), NULL, &p);
	ID3D11Device_CreateInputLayout(device, &el, 1,
				       ID3D10Blob_GetBufferPointer(vb),
				       ID3D10Blob_GetBufferSize(vb), &il);
	ID3D11Device_CreateSamplerState(device, &sd, &smp);
	if (!v || !p || !il)
		goto out;
	ID3D11DeviceContext_UpdateSubresource(dc, (ID3D11Resource *)cbs[0], 0,
					      NULL, vc, 0, 0);
	ID3D11DeviceContext_UpdateSubresource(dc, (ID3D11Resource *)cbs[1], 0,
					      NULL, pc, 0, 0);
	ID3D11DeviceContext_UpdateSubresource(dc, (ID3D11Resource *)cbs[2], 0,
					      NULL, &aux, 0, 0);
	ID3D11DeviceContext_VSSetConstantBuffers(dc, 0, 1, &cbs[0]);
	ID3D11DeviceContext_VSSetConstantBuffers(dc, 2, 1, &cbs[2]);
	ID3D11DeviceContext_PSSetConstantBuffers(dc, 1, 2, &cbs[1]);
	ID3D11DeviceContext_PSSetShaderResources(dc, 0, 1, &srv);
	ID3D11DeviceContext_PSSetSamplers(dc, 0, 1, &smp);
	ID3D11DeviceContext_IASetInputLayout(dc, il);
	ID3D11DeviceContext_IASetVertexBuffers(dc, 0, 1, &vbuf, &stride, &off);
	ID3D11DeviceContext_VSSetShader(dc, v, NULL, 0);
	ID3D11DeviceContext_PSSetShader(dc, p, NULL, 0);
	ID3D11DeviceContext_ClearRenderTargetView(dc, rtv, clear);
	ID3D11DeviceContext_Draw(dc, 1, 0);
	ID3D11DeviceContext_CopyResource(dc, (ID3D11Resource *)staging,
					 (ID3D11Resource *)target);
	if (SUCCEEDED(ID3D11DeviceContext_Map(dc, (ID3D11Resource *)staging, 0,
					      D3D11_MAP_READ, 0, &m))) {
		memcpy(out, m.pData, 16);
		ID3D11DeviceContext_Unmap(dc, (ID3D11Resource *)staging, 0);
		ok = 1;
	}
out:
	if (smp)
		ID3D11SamplerState_Release(smp);
	if (il)
		ID3D11InputLayout_Release(il);
	if (v)
		ID3D11VertexShader_Release(v);
	if (p)
		ID3D11PixelShader_Release(p);
	if (vb)
		ID3D10Blob_Release(vb);
	if (pb)
		ID3D10Blob_Release(pb);
	return ok;
}

static int same(float a, float b)
{
	if (isnan(b))
		return isnan(a);
	if (isinf(b))
		return a == b;
	return fabsf(a - b) <= 1e-5f * (1 + fabsf(b));
}

static void expect(const char *name, const float got[4], const float want[4],
		   unsigned int mask)
{
	unsigned int k;

	for (k = 0; k < 4; ++k)
		if ((mask >> k) & 1 && !same(got[k], want[k])) {
			printf("FAIL %s: got (%g, %g, %g, %g), want (%g, %g, %g, %g)\n",
			       name, got[0], got[1], got[2], got[3], want[0],
			       want[1], want[2], want[3]);
			g_fail++;
			return;
		}
	g_pass++;
}

/* A pixel shader of one instruction on c0 (and c1), result in oC0. */
static void ps_case(const char *name, unsigned int op, unsigned int nsrc,
		    unsigned int mask, const float c0[4], const float c1[4],
		    const float want[4])
{
	static struct sm_hlsl_vs_consts vc;
	static struct sm_hlsl_ps_consts pc;
	struct prog vs, ps;
	float got[4];

	plain_vs(&vs);
	begin(&ps, 1);
	put(&ps, O_MOV, 2, dst(T_TEMP, 0, 15), src(T_CONST, 2, XYZW, 0));
	if (nsrc == 1)
		put(&ps, op, 2, dst(T_TEMP, 0, mask), src(T_CONST, 0, XYZW, 0));
	else if (nsrc == 2)
		put(&ps, op, 3, dst(T_TEMP, 0, mask), src(T_CONST, 0, XYZW, 0),
		    src(T_CONST, 1, XYZW, 0));
	else /* the second source again as the third */
		put(&ps, op, 4, dst(T_TEMP, 0, mask), src(T_CONST, 0, XYZW, 0),
		    src(T_CONST, 1, XYZW, 0), src(T_CONST, 1, XYZW, 0));
	put(&ps, O_MOV, 2, dst(T_COLOROUT, 0, 15), src(T_TEMP, 0, XYZW, 0));
	finish(&ps);
	memset(&pc, 0, sizeof(pc));
	memcpy(pc.c[0], c0, 16);
	if (c1)
		memcpy(pc.c[1], c1, 16);
	if (!draw(&vs, &ps, NULL, &vc, &pc, NULL, got)) {
		printf("FAIL %s: did not run\n", name);
		g_fail++;
		return;
	}
	expect(name, got, want, 15);
}

/* Scalar ops replicate .x of the first source (swizzle .xxxx). */
static void scalar_case(const char *name, unsigned int op, float x, float y,
			float want)
{
	const float c0[4] = { x, x, x, x }, c1[4] = { y, y, y, y };
	const float w[4] = { want, want, want, want };

	ps_case(name, op, op == O_POW ? 2 : 1, 15, c0, c1, w);
}

/* cmp: src0 >= 0 picks src1, else src2. -0 counts as >= 0. */
static void cmp_case(void)
{
	static struct sm_hlsl_vs_consts vc;
	static struct sm_hlsl_ps_consts pc;
	const float want[4] = { 1, 1, 2, 2 };
	struct prog vs, ps;
	float got[4];

	plain_vs(&vs);
	begin(&ps, 1);
	put(&ps, O_CMP, 4, dst(T_COLOROUT, 0, 15), src(T_CONST, 0, XYZW, 0),
	    src(T_CONST, 1, XYZW, 0), src(T_CONST, 2, XYZW, 0));
	finish(&ps);
	memset(&pc, 0, sizeof(pc));
	pc.c[0][0] = -0.0f;
	pc.c[0][1] = 0.0f;
	pc.c[0][2] = -1e-30f;
	pc.c[0][3] = -INFINITY;
	pc.c[1][0] = pc.c[1][1] = pc.c[1][2] = pc.c[1][3] = 1;
	pc.c[2][0] = pc.c[2][1] = pc.c[2][2] = pc.c[2][3] = 2;
	if (draw(&vs, &ps, NULL, &vc, &pc, NULL, got))
		expect("cmp", got, want, 15);
}

/*
 * mova rounds to nearest (vs 2.0 and up), then a relative constant read.
 * c0.x = 1.5 gives a0.x = 2 and c[2 + 4]; c0.y = -0.6 gives -1 and c[3].
 */
static void mova_case(void)
{
	static struct sm_hlsl_vs_consts vc;
	static struct sm_hlsl_ps_consts pc;
	const float want[4] = { 60, 30, 0, 0 };
	struct prog vs, ps;
	float got[4];
	unsigned int i;

	begin(&vs, 0);
	dcl(&vs, SM_POSITION, 0, dst(T_INPUT, 0, 15));
	dcl(&vs, SM_POSITION, 0, dst(T_OUTPUT, 0, 15));
	dcl(&vs, SM_TEXCOORD, 0, dst(T_OUTPUT, 1, 15));
	put(&vs, O_MOV, 2, dst(T_OUTPUT, 0, 15), src(T_INPUT, 0, XYZW, 0));
	put(&vs, O_MOVA, 2, dst(T_ADDR, 0, 3), src(T_CONST, 0, XYZW, 0));
	put(&vs, O_MOV, 3, dst(T_OUTPUT, 1, 1),
	    src(T_CONST, 4, XYZW, 0) | 1u << 13, src(T_ADDR, 0, 0x00, 0));
	put(&vs, O_MOV, 3, dst(T_OUTPUT, 1, 2),
	    src(T_CONST, 4, XYZW, 0) | 1u << 13, src(T_ADDR, 0, 0x55, 0));
	finish(&vs);
	begin(&ps, 1);
	dcl(&ps, SM_TEXCOORD, 0, dst(T_INPUT, 0, 15));
	put(&ps, O_MOV, 2, dst(T_COLOROUT, 0, 15), src(T_INPUT, 0, XYZW, 0));
	finish(&ps);
	memset(&vc, 0, sizeof(vc));
	vc.c[0][0] = 1.5f;
	vc.c[0][1] = -0.6f;
	for (i = 1; i < 10; ++i)
		vc.c[i][0] = vc.c[i][1] = (float)(i * 10);
	if (draw(&vs, &ps, NULL, &vc, &pc, NULL, got))
		expect("mova", got, want, 3);
}

/* loop aL, i0 = (3, 1, 2): adds c[aL + 4] for aL = 1, 3, 5. */
static void loop_case(void)
{
	static struct sm_hlsl_vs_consts vc;
	static struct sm_hlsl_ps_consts pc;
	const float want[4] = { 5 + 7 + 9, 0, 0, 0 };
	struct prog vs, ps;
	float got[4];
	unsigned int i;

	begin(&vs, 0);
	dcl(&vs, SM_POSITION, 0, dst(T_INPUT, 0, 15));
	dcl(&vs, SM_POSITION, 0, dst(T_OUTPUT, 0, 15));
	dcl(&vs, SM_TEXCOORD, 0, dst(T_OUTPUT, 1, 15));
	put(&vs, O_DEFI, 5, dst(T_CONSTINT, 0, 15), 3u, 1u, 2u, 0u);
	put(&vs, O_MOV, 2, dst(T_OUTPUT, 0, 15), src(T_INPUT, 0, XYZW, 0));
	put(&vs, O_MOV, 2, dst(T_TEMP, 0, 15), src(T_CONST, 0, XYZW, 0));
	put(&vs, O_LOOP, 2, src(T_LOOPREG, 0, XYZW, 0),
	    src(T_CONSTINT, 0, XYZW, 0));
	put(&vs, O_ADD, 4, dst(T_TEMP, 0, 15), src(T_TEMP, 0, XYZW, 0),
	    src(T_CONST, 4, XYZW, 0) | 1u << 13, src(T_LOOPREG, 0, 0, 0));
	put(&vs, O_ENDLOOP, 0);
	put(&vs, O_MOV, 2, dst(T_OUTPUT, 1, 15), src(T_TEMP, 0, XYZW, 0));
	finish(&vs);
	begin(&ps, 1);
	dcl(&ps, SM_TEXCOORD, 0, dst(T_INPUT, 0, 15));
	put(&ps, O_MOV, 2, dst(T_COLOROUT, 0, 15), src(T_INPUT, 0, XYZW, 0));
	finish(&ps);
	memset(&vc, 0, sizeof(vc));
	for (i = 0; i < 16; ++i)
		vc.c[4 + i][0] = (float)(4 + i);
	if (draw(&vs, &ps, NULL, &vc, &pc, NULL, got))
		expect("loop", got, want, 1);
}

/* An R32_FLOAT texture reads (r, 1, 1, 1) in D3D9; tex_one makes it so. */
static void tex_one_case(void)
{
	static struct sm_hlsl_vs_consts vc;
	static struct sm_hlsl_ps_consts pc;
	static const float texel = 0.25f;
	const float want[4] = { 0.25f, 1, 1, 1 };
	D3D11_TEXTURE2D_DESC td = { 1,
				    1,
				    1,
				    1,
				    DXGI_FORMAT_R32_FLOAT,
				    { 1, 0 },
				    D3D11_USAGE_DEFAULT,
				    D3D11_BIND_SHADER_RESOURCE };
	D3D11_SUBRESOURCE_DATA init = { &texel, 4 };
	ID3D11Texture2D *tex = NULL;
	ID3D11ShaderResourceView *srv = NULL;
	SmOpts o;
	struct prog vs, ps;
	float got[4];

	ID3D11Device_CreateTexture2D(device, &td, &init, &tex);
	ID3D11Device_CreateShaderResourceView(device, (ID3D11Resource *)tex,
					      NULL, &srv);
	plain_vs(&vs);
	begin(&ps, 1);
	dcl(&ps, SM_TEXCOORD, 0, dst(T_INPUT, 0, 15));
	dcl_sampler(&ps, 0, 2);
	put(&ps, O_TEX, 3, dst(T_COLOROUT, 0, 15), src(T_INPUT, 0, XYZW, 0),
	    src(T_SAMPLER, 0, XYZW, 0));
	finish(&ps);
	memset(&o, 0, sizeof(o));
	o.tex_one[0] = 0xE;
	memset(&vc, 0, sizeof(vc));
	if (draw(&vs, &ps, &o, &vc, &pc, srv, got))
		expect("tex_one", got, want, 15);
	ID3D11ShaderResourceView_Release(srv);
	ID3D11Texture2D_Release(tex);
}

int main(void)
{
	const float lit_in[4] = { 0.5f, 0.25f, 0, 2 };
	const float lit_out[4] = { 1, 0.5f, 0.0625f, 1 };
	const float half_pi[4] = { 1.57079633f, 0, 0, 0 };
	const float sc_out[4] = { 0, 1, 0, 0 };
	const float nrm_in[4] = { 3, 4, 0, 5 };
	const float nrm_out[4] = { 0.6f, 0.8f, 0, 1 };
	const float mul_a[4] = { 0, INFINITY, NAN, 2 };
	const float mul_b[4] = { INFINITY, 0, 0, 3 };
	const float mul_out[4] = { 0, 0, 0, 6 };
	const float mad_out[4] = { INFINITY, 0, 0, 9 };
	const float dp_a[4] = { 0, 1, 2, NAN };
	const float dp_b[4] = { INFINITY, 2, 3, 0 };
	const float dp_out[4] = { 8, 8, 8, 8 };

	if (!setup()) {
		printf("no WARP device\n");
		return 2;
	}
	scalar_case("rcp 0", O_RCP, 0, 0, INFINITY);
	scalar_case("rcp -0", O_RCP, -0.0f, 0, INFINITY);
	scalar_case("rcp 4", O_RCP, 4, 0, 0.25f);
	scalar_case("rsq 0", O_RSQ, 0, 0, INFINITY);
	scalar_case("rsq -4", O_RSQ, -4, 0, 0.5f);
	scalar_case("log 0", O_LOG, 0, 0, -INFINITY);
	scalar_case("log -8", O_LOG, -8, 0, 3);
	scalar_case("exp 3", O_EXP, 3, 0, 8);
	scalar_case("pow 0^0", O_POW, 0, 0, 1);
	scalar_case("pow -2^2", O_POW, -2, 2, 4);
	scalar_case("pow 0^-1", O_POW, 0, -1, INFINITY);
	ps_case("lit", O_LIT, 1, 15, lit_in, NULL, lit_out);
	ps_case("sincos", O_SINCOS, 1, 3, half_pi, NULL, sc_out);
	ps_case("nrm", O_NRM, 1, 15, nrm_in, NULL, nrm_out);
	ps_case("mul 0 * inf", O_MUL, 2, 15, mul_a, mul_b, mul_out);
	ps_case("mad 0 * inf", O_MAD, 3, 15, mul_a, mul_b, mad_out);
	ps_case("dp3 0 * inf", O_DP3, 2, 15, dp_a, dp_b, dp_out);
	cmp_case();
	mova_case();
	loop_case();
	tex_one_case();
	printf("passed %u, failed %u\n", g_pass, g_fail);
	return g_fail ? 1 : 0;
}
