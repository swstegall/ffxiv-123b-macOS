/*
 * The Direct3D 9 back end on Direct3D 11 (gfx9.h), for Windows. Shaders are
 * sm_hlsl.c's HLSL, compiled to DXBC with D3DCompile and kept on disk.
 *
 * D3D11 keeps D3D9's conventions: clip space y points up, z runs 0 to 1,
 * winding and rasterization rules are the same, and the enums for compares,
 * stencil, blending and addressing carry D3D9's numbers (gfx9_dxgi.h). Only
 * pixel centres differ, and the shaders move positions half a pixel as on
 * the other back ends. So the aim here is the retail picture, bit for bit
 * where the hardware allows.
 *
 * Threads: every call comes under the D3D lock (thunk.c), so the immediate
 * context is used directly from whichever thread calls.
 *
 * Per draw: shader variants and input layouts come from caches; states are
 * immutable objects cached by key; constants go through one ring buffer
 * with D3D11.1 offsets and only when they changed; client vertices and
 * indices go through another. Bindings are compared against what is bound,
 * so only changes reach the driver.
 *
 * Settings:
 * - XIV_D3D_DEBUG=1 turns on the debug layer and logs its messages.
 * - XIV_D3D_PROF=1 logs frame time, draws and state changes every 600 frames.
 * - XIV_D3D_CACHE=<dir> keeps compiled shaders there (empty: no cache).
 * - XIV_D3D_DUMP=<dir> writes every HLSL source.
 * - XIV_D3D_SYNC=1 compiles shaders on the spot instead of in the
 *   background (frames wait, but nothing is ever missing from one).
 * - XIV_VSYNC=0 presents without waiting for the display.
 */
#define COBJMACROS
#define CINTERFACE
#include <windows.h>
#include <d3d11_1.h>
#include <d3dcompiler.h>
#include <dxgi1_6.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <SDL3/SDL.h>

#include "gfx9.h"
#include "gfx9_dxgi.h"
#include "gfx9_dxgi_pace.h"
#include "gfx9_fps.h"
#include "plat.h"
#include "sm_hlsl.h"

void rt_log(const char *fmt, ...);
uint64_t rt_monotonic_ns(void);

int dx_has_565, dx_has_5551, dx_has_4444, dx_has_bgrx_rt;

static ID3D11Device *g_dev;
static ID3D11Device1 *g_dev1;
static ID3D11DeviceContext *g_ctx;
static ID3D11DeviceContext1 *g_ctx1;
static IDXGISwapChain1 *g_swap;
static HWND g_hwnd;
static SDL_Window *g_win;
static int g_vsync, g_tearing, g_cb_offsets, g_debug, g_prof;
static uint32_t g_swap_w, g_swap_h;
static ID3D11InfoQueue *g_info;

/*
 * XIV_D3D_PROF: the time spent in each kind of call, per frame. A scope
 * timer, so early returns count too.
 */
enum { P_DRAW, P_SHADER, P_TEX_UP, P_BUF_UP, P_READ, P_FINISH, P_CLEAR,
       P_STRETCH, P_TARGETS, P_PRESENT, P_N };
static const char *const g_pname[P_N] = {
	"draw", "shader", "tex up", "buf up", "read", "finish", "clear",
	"stretch", "targets", "present"
};
static uint64_t g_pt[P_N], g_pn[P_N];

typedef struct {
	uint64_t t0;
	int k;
} ProfScope;

static void prof_end(ProfScope *s)
{
	if (s->t0) {
		g_pt[s->k] += rt_monotonic_ns() - s->t0;
		g_pn[s->k]++;
	}
}

#define PROF(k)                                                    \
	ProfScope prof_scope_ __attribute__((cleanup(prof_end))) = { \
		g_prof ? rt_monotonic_ns() : 0, (k)                  \
	}

const uint64_t g9_window_flags;
void (*g9_pace_hook)(uint32_t fps);
volatile int navdraw_on;

static uint64_t fnv64(const void *p, size_t n)
{
	const uint8_t *b = p;
	uint64_t h = 0xcbf29ce484222325ull;

	for (size_t i = 0; i < n; ++i)
		h = (h ^ b[i]) * 0x100000001b3ull;
	return h;
}

static void log_debug_messages(void)
{
	if (!g_info)
		return;
	UINT64 n = ID3D11InfoQueue_GetNumStoredMessages(g_info);

	for (UINT64 i = 0; i < n && i < 32; ++i) {
		SIZE_T len = 0;

		ID3D11InfoQueue_GetMessage(g_info, i, NULL, &len);
		D3D11_MESSAGE *m = malloc(len);

		if (m && SUCCEEDED(ID3D11InfoQueue_GetMessage(g_info, i, m,
							      &len)))
			rt_log("[d3d11] %.*s\n", (int)m->DescriptionByteLength,
			       m->pDescription);
		free(m);
	}
	ID3D11InfoQueue_ClearStoredMessages(g_info);
}

/* --- a cache: key bytes to an object (open addressing) ------------------ */
typedef struct CEnt {
	uint64_t h;
	void *key;
	uint32_t klen;
	void *val;
} CEnt;

typedef struct Cache {
	CEnt *e;
	uint32_t cap, n;
} Cache;

static void *cache_get(Cache *c, const void *key, uint32_t klen, uint64_t *hp)
{
	uint64_t h = fnv64(key, klen) | 1;

	*hp = h;
	if (!c->cap)
		return NULL;
	for (uint32_t i = (uint32_t)h & (c->cap - 1);;
	     i = (i + 1) & (c->cap - 1)) {
		CEnt *e = &c->e[i];

		if (!e->h)
			return NULL;
		if (e->h == h && e->klen == klen && !memcmp(e->key, key, klen))
			return e->val;
	}
}

static void cache_put(Cache *c, const void *key, uint32_t klen, uint64_t h,
		      void *val)
{
	if (2 * (c->n + 1) > c->cap) {
		Cache o = *c;

		c->cap = o.cap ? 2 * o.cap : 256;
		c->e = calloc(c->cap, sizeof(*c->e));
		c->n = 0;
		for (uint32_t i = 0; i < o.cap; ++i)
			if (o.e[i].h) {
				uint32_t j = (uint32_t)o.e[i].h & (c->cap - 1);

				while (c->e[j].h)
					j = (j + 1) & (c->cap - 1);
				c->e[j] = o.e[i];
				c->n++;
			}
		free(o.e);
	}
	uint32_t i = (uint32_t)h & (c->cap - 1);

	while (c->e[i].h)
		i = (i + 1) & (c->cap - 1);
	c->e[i].h = h;
	c->e[i].key = malloc(klen);
	memcpy(c->e[i].key, key, klen);
	c->e[i].klen = klen;
	c->e[i].val = val;
	c->n++;
}

/* --- formats ------------------------------------------------------------ */
static int format_listed(uint32_t f, int use)
{
	switch (f) {
	case F_A8R8G8B8:
	case F_X8R8G8B8:
	case F_A8B8G8R8:
	case F_X8B8G8R8:
	case F_R5G6B5:
	case F_X1R5G5B5:
	case F_A1R5G5B5:
	case F_A4R4G4B4:
	case F_A2B10G10R10:
	case F_A2R10G10B10:
	case F_G16R16:
	case F_A16B16G16R16:
	case F_R16F:
	case F_G16R16F:
	case F_A16B16G16R16F:
	case F_R32F:
	case F_G32R32F:
	case F_A32B32G32R32F:
		return use != G9_USE_DEPTH;
	case F_A8:
	case F_L8:
	case F_A8L8:
	case F_A4L4:
	case F_L16:
	case F_V8U8:
	case F_Q8W8V8U8:
	case F_V16U16:
	case F_DXT1:
	case F_DXT2:
	case F_DXT3:
	case F_DXT4:
	case F_DXT5:
	case F_ATI1:
	case F_ATI2:
	case F_X4R4G4B4:
		return use == G9_USE_SAMPLE;
	case F_D16:
	case F_D16_LOCKABLE:
	case F_D32:
	case F_D24X8:
	case F_D24S8:
	case F_D24FS8:
	case F_D32F_LOCKABLE:
	case F_INTZ:
	case F_DF24:
	case F_DF16:
		return use == G9_USE_DEPTH || use == G9_USE_SAMPLE;
	case F_NULL:
		return use == G9_USE_RT;
	default:
		return 0;
	}
}

int g9_format_ok(uint32_t f, int use)
{
	if (f == G9_FMT_ATOC)
		return use == G9_USE_SAMPLE;
	if (!format_listed(f, use))
		return 0;
	if (!g_dev || f == F_NULL)
		return 1;
	DxFmt m = dx_fmt(f);
	UINT sup = 0;

	if (FAILED(ID3D11Device_CheckFormatSupport(
		    g_dev, use == G9_USE_SAMPLE ? m.srv : m.rtv, &sup)))
		return 0;
	if (use == G9_USE_RT)
		return !!(sup & D3D11_FORMAT_SUPPORT_RENDER_TARGET);
	if (use == G9_USE_DEPTH)
		return !!(sup & D3D11_FORMAT_SUPPORT_DEPTH_STENCIL);
	return !!(sup & D3D11_FORMAT_SUPPORT_SHADER_SAMPLE);
}

/* --- resources ---------------------------------------------------------- */
struct G9Tex {
	int type, use;
	uint32_t fmt, w, h, d, levels, layers;
	DxFmt f;
	ID3D11Resource *res;
	ID3D11ShaderResourceView *srv, *srv_srgb;
	/* render target views by face * 16 + level, plain and sRGB */
	ID3D11RenderTargetView *rtv[6 * 16][2];
	ID3D11DepthStencilView *dsv, *dsv_ro;
	int mips; /* made with GENERATE_MIPS */
	uint32_t samples; /* 1, or a multisampled target */
	struct G9Tex *resolved; /* a multisampled target's single-sample twin */
};

struct G9Buf {
	ID3D11Buffer *buf;
	uint32_t size;
};

static void level_dims(const G9Tex *t, uint32_t level, uint32_t *w,
		       uint32_t *h, uint32_t *d)
{
	*w = t->w >> level ? t->w >> level : 1;
	*h = t->h >> level ? t->h >> level : 1;
	*d = t->d >> level ? t->d >> level : 1;
}

static ID3D11ShaderResourceView *srv_new(G9Tex *t, DXGI_FORMAT f)
{
	D3D11_SHADER_RESOURCE_VIEW_DESC d;
	ID3D11ShaderResourceView *v = NULL;

	memset(&d, 0, sizeof(d));
	d.Format = f;
	if (t->type == G9_TEX_CUBE) {
		d.ViewDimension = D3D11_SRV_DIMENSION_TEXTURECUBE;
		d.TextureCube.MipLevels = t->levels;
	} else if (t->type == G9_TEX_3D) {
		d.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE3D;
		d.Texture3D.MipLevels = t->levels;
	} else {
		d.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
		d.Texture2D.MipLevels = t->levels;
	}
	if (FAILED(ID3D11Device_CreateShaderResourceView(g_dev, t->res, &d,
							 &v)))
		return NULL;
	return v;
}

int g9_msaa_ok(uint32_t f, int use, uint32_t samples)
{
	UINT q = 0;

	if (!g_dev || samples < 2 || samples > 16 || use == G9_USE_SAMPLE ||
	    !format_listed(f, use) || f == F_NULL)
		return 0;
	return SUCCEEDED(ID3D11Device_CheckMultisampleQualityLevels(
		       g_dev, dx_fmt(f).rtv, samples, &q)) &&
	       q > 0;
}

static G9Tex *tex_make(int type, uint32_t fmt, uint32_t w, uint32_t h,
		       uint32_t depth, uint32_t levels, int use,
		       uint32_t samples)
{
	if (!g_dev || fmt == F_NULL)
		return NULL;
	G9Tex *t = calloc(1, sizeof(*t));

	t->type = type, t->use = use, t->fmt = fmt;
	t->w = w ? w : 1, t->h = h ? h : 1, t->d = depth ? depth : 1;
	t->levels = levels ? levels : 1;
	t->layers = type == G9_TEX_CUBE ? 6 : 1;
	t->samples = samples > 1 ? samples : 1;
	t->f = dx_fmt(fmt);
	HRESULT hr;
	UINT bind = D3D11_BIND_SHADER_RESOURCE, misc = 0;

	if (use == G9_USE_RT)
		bind |= D3D11_BIND_RENDER_TARGET;
	if (use == G9_USE_DEPTH || t->f.depth)
		bind = D3D11_BIND_DEPTH_STENCIL | D3D11_BIND_SHADER_RESOURCE;
	/* D3D9 never samples a multisampled surface: it is resolved first */
	if (t->samples > 1)
		bind &= ~(UINT)D3D11_BIND_SHADER_RESOURCE;
	/* textures the game may ask to mipmap itself (AUTOGENMIPMAP) */
	if (use == G9_USE_SAMPLE && t->levels > 1 && !t->f.block &&
	    !t->f.depth && type != G9_TEX_3D) {
		UINT sup = 0;

		ID3D11Device_CheckFormatSupport(g_dev, t->f.srv, &sup);
		if ((sup & D3D11_FORMAT_SUPPORT_MIP_AUTOGEN) &&
		    (sup & D3D11_FORMAT_SUPPORT_RENDER_TARGET)) {
			bind |= D3D11_BIND_RENDER_TARGET;
			misc |= D3D11_RESOURCE_MISC_GENERATE_MIPS;
			t->mips = 1;
		}
	}
	if (type == G9_TEX_3D) {
		D3D11_TEXTURE3D_DESC d = {
			t->w, t->h, t->d, t->levels, t->f.res,
			D3D11_USAGE_DEFAULT, bind, 0, misc
		};
		hr = ID3D11Device_CreateTexture3D(g_dev, &d, NULL,
						  (ID3D11Texture3D **)&t->res);
	} else {
		D3D11_TEXTURE2D_DESC d;

		memset(&d, 0, sizeof(d));
		d.Width = t->w, d.Height = t->h;
		d.MipLevels = t->levels, d.ArraySize = t->layers;
		d.Format = t->f.res;
		d.SampleDesc.Count = t->samples;
		d.Usage = D3D11_USAGE_DEFAULT;
		d.BindFlags = bind;
		d.MiscFlags = misc | (type == G9_TEX_CUBE ?
					      D3D11_RESOURCE_MISC_TEXTURECUBE :
					      0);
		hr = ID3D11Device_CreateTexture2D(g_dev, &d, NULL,
						  (ID3D11Texture2D **)&t->res);
	}
	if (FAILED(hr)) {
		rt_log("[d3d11] texture %ux%ux%u format %08x (%d) use %d: %08lx\n",
		       w, h, depth, fmt, t->f.res, use, (unsigned long)hr);
		free(t);
		return NULL;
	}
	if (t->samples > 1)
		return t;
	t->srv = srv_new(t, t->f.srv);
	if (t->f.srgb)
		t->srv_srgb = srv_new(t, t->f.srgb);
	return t;
}

G9Tex *g9_tex_create(int type, uint32_t fmt, uint32_t w, uint32_t h,
		     uint32_t depth, uint32_t levels, int use)
{
	return tex_make(type, fmt, w, h, depth, levels, use, 1);
}

G9Tex *g9_tex_create_ms(uint32_t fmt, uint32_t w, uint32_t h, int use,
			uint32_t samples)
{
	return tex_make(G9_TEX_2D, fmt, w, h, 1, 1, use, samples);
}

/*
 * A multisampled target resolved into its single-sample twin, made on first
 * use. Anything that reads the target reads the twin.
 */
static G9Tex *resolve(G9Tex *t)
{
	if (t->samples < 2)
		return t;
	if (t->f.depth)
		return NULL;
	if (!t->resolved)
		t->resolved = tex_make(G9_TEX_2D, t->fmt, t->w, t->h, 1, 1,
				       G9_USE_RT, 1);
	if (!t->resolved)
		return NULL;
	ID3D11DeviceContext_ResolveSubresource(g_ctx, t->resolved->res, 0,
					       t->res, 0, t->f.rtv);
	return t->resolved;
}

static ID3D11RenderTargetView *rtv_of(G9Tex *t, uint32_t face, uint32_t level,
				      int srgb)
{
	uint32_t i = (face % 6) * 16 + (level & 15);

	srgb = srgb && t->f.rtv_srgb;
	if (t->rtv[i][srgb])
		return t->rtv[i][srgb];
	D3D11_RENDER_TARGET_VIEW_DESC d;

	memset(&d, 0, sizeof(d));
	d.Format = srgb ? t->f.rtv_srgb : t->f.rtv;
	if (t->type == G9_TEX_CUBE) {
		d.ViewDimension = D3D11_RTV_DIMENSION_TEXTURE2DARRAY;
		d.Texture2DArray.MipSlice = level;
		d.Texture2DArray.FirstArraySlice = face;
		d.Texture2DArray.ArraySize = 1;
	} else if (t->samples > 1) {
		d.ViewDimension = D3D11_RTV_DIMENSION_TEXTURE2DMS;
	} else {
		d.ViewDimension = D3D11_RTV_DIMENSION_TEXTURE2D;
		d.Texture2D.MipSlice = level;
	}
	ID3D11Device_CreateRenderTargetView(g_dev, t->res, &d,
					    &t->rtv[i][srgb]);
	return t->rtv[i][srgb];
}

static ID3D11DepthStencilView *dsv_of(G9Tex *t, int read_only)
{
	ID3D11DepthStencilView **v = read_only ? &t->dsv_ro : &t->dsv;

	if (*v)
		return *v;
	D3D11_DEPTH_STENCIL_VIEW_DESC d;

	memset(&d, 0, sizeof(d));
	d.Format = t->f.rtv;
	d.ViewDimension = t->samples > 1 ? D3D11_DSV_DIMENSION_TEXTURE2DMS :
					   D3D11_DSV_DIMENSION_TEXTURE2D;
	if (read_only)
		d.Flags = D3D11_DSV_READ_ONLY_DEPTH |
			  (t->f.stencil ? D3D11_DSV_READ_ONLY_STENCIL : 0);
	ID3D11Device_CreateDepthStencilView(g_dev, t->res, &d, v);
	return *v;
}

/* a texture the bound state still names is unbound before it goes */
static void forget_tex(G9Tex *t);

void g9_tex_destroy(G9Tex *t)
{
	if (!t)
		return;
	g9_tex_destroy(t->resolved);
	forget_tex(t);
	for (int i = 0; i < 6 * 16; ++i)
		for (int s = 0; s < 2; ++s)
			if (t->rtv[i][s])
				ID3D11RenderTargetView_Release(t->rtv[i][s]);
	if (t->dsv)
		ID3D11DepthStencilView_Release(t->dsv);
	if (t->dsv_ro)
		ID3D11DepthStencilView_Release(t->dsv_ro);
	if (t->srv)
		ID3D11ShaderResourceView_Release(t->srv);
	if (t->srv_srgb)
		ID3D11ShaderResourceView_Release(t->srv_srgb);
	if (t->res)
		ID3D11Resource_Release(t->res);
	free(t);
}

static uint32_t subres(const G9Tex *t, uint32_t face, uint32_t level)
{
	return (t->type == G9_TEX_CUBE ? face : 0) * t->levels + level;
}

void g9_tex_upload(G9Tex *t, uint32_t face, uint32_t level, uint32_t x,
		   uint32_t y, uint32_t z, uint32_t w, uint32_t h, uint32_t d,
		   const void *src, uint32_t pitch, uint32_t slice)
{
	PROF(P_TEX_UP);

	if (!t || !src || level >= t->levels || !w || !h)
		return;
	D3D11_BOX box = { x, y, z, x + w, y + h, z + (d ? d : 1) };
	uint32_t lw, lh, ld;

	level_dims(t, level, &lw, &lh, &ld);
	if (t->f.block) {
		/* whole blocks; the last row and column may hang over */
		box.left &= ~3u, box.top &= ~3u;
		box.right = (box.right + 3) & ~3u;
		box.bottom = (box.bottom + 3) & ~3u;
		uint32_t bw = (lw + 3) & ~3u, bh = (lh + 3) & ~3u;

		if (box.right > bw)
			box.right = bw;
		if (box.bottom > bh)
			box.bottom = bh;
	}
	if (!t->f.conv) {
		ID3D11DeviceContext_UpdateSubresource(
			g_ctx, t->res, subres(t, face, level), &box, src, pitch,
			slice);
		return;
	}
	uint32_t dpitch = w * t->f.vtexel, nd = d ? d : 1;
	uint8_t *buf = malloc((size_t)dpitch * h * nd);

	if (!buf)
		return;
	for (uint32_t k = 0; k < nd; ++k)
		for (uint32_t r = 0; r < h; ++r)
			dx_convert_row(t->f.conv,
				       (const uint8_t *)src + k * slice +
					       r * pitch,
				       buf + (k * h + r) * dpitch, w);
	ID3D11DeviceContext_UpdateSubresource(g_ctx, t->res,
					      subres(t, face, level), &box,
					      buf, dpitch, dpitch * h);
	free(buf);
}

void g9_tex_read(G9Tex *t, uint32_t face, uint32_t level, void *dst,
		 uint32_t pitch)
{
	PROF(P_READ);

	if (!t || !dst || level >= t->levels || t->type == G9_TEX_3D ||
	    !(t = resolve(t)))
		return;
	uint32_t w, h, d;

	level_dims(t, level, &w, &h, &d);
	D3D11_TEXTURE2D_DESC sd;

	memset(&sd, 0, sizeof(sd));
	sd.Width = w, sd.Height = h, sd.MipLevels = 1, sd.ArraySize = 1;
	sd.Format = t->f.res, sd.SampleDesc.Count = 1;
	sd.Usage = D3D11_USAGE_STAGING;
	sd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
	ID3D11Texture2D *st = NULL;

	if (FAILED(ID3D11Device_CreateTexture2D(g_dev, &sd, NULL, &st)))
		return;
	ID3D11DeviceContext_CopySubresourceRegion(
		g_ctx, (ID3D11Resource *)st, 0, 0, 0, 0, t->res,
		subres(t, face, level), NULL);
	D3D11_MAPPED_SUBRESOURCE m;

	if (SUCCEEDED(ID3D11DeviceContext_Map(g_ctx, (ID3D11Resource *)st, 0,
					      D3D11_MAP_READ, 0, &m))) {
		uint32_t row = t->f.block ? ((w + 3) / 4) * t->f.block :
					    w * t->f.texel;
		uint32_t rows = t->f.block ? (h + 3) / 4 : h;

		for (uint32_t r = 0; r < rows; ++r) {
			const uint8_t *s = (const uint8_t *)m.pData +
					   (size_t)r * m.RowPitch;
			uint8_t *o = (uint8_t *)dst + (size_t)r * pitch;

			if (!t->f.conv) {
				memcpy(o, s, row);
			} else if (t->f.conv == DXC_L8) {
				for (uint32_t x = 0; x < w; ++x)
					o[x] = s[4 * x];
			} else if (t->f.vtexel == 4 && t->f.texel == 4) {
				memcpy(o, s, row);
			} else {
				memset(o, 0, row);
			}
		}
		ID3D11DeviceContext_Unmap(g_ctx, (ID3D11Resource *)st, 0);
	}
	ID3D11Texture2D_Release(st);
}

void g9_tex_gen_mips(G9Tex *t)
{
	if (t && t->mips && t->srv)
		ID3D11DeviceContext_GenerateMips(g_ctx, t->srv);
}

G9Buf *g9_buf_create(uint32_t size)
{
	if (!g_dev || !size)
		return NULL;
	G9Buf *b = calloc(1, sizeof(*b));
	D3D11_BUFFER_DESC d = { (size + 15) & ~15u, D3D11_USAGE_DEFAULT,
				D3D11_BIND_VERTEX_BUFFER |
					D3D11_BIND_INDEX_BUFFER,
				0, 0, 0 };

	b->size = size;
	if (FAILED(ID3D11Device_CreateBuffer(g_dev, &d, NULL, &b->buf))) {
		free(b);
		return NULL;
	}
	return b;
}

static void forget_buf(G9Buf *b);

void g9_buf_destroy(G9Buf *b)
{
	if (!b)
		return;
	forget_buf(b);
	ID3D11Buffer_Release(b->buf);
	free(b);
}

void g9_buf_upload(G9Buf *b, uint32_t offset, const void *data, uint32_t size)
{
	PROF(P_BUF_UP);

	if (!b || !data || offset >= b->size)
		return;
	if (size > b->size - offset)
		size = b->size - offset;
	D3D11_BOX box = { offset, 0, 0, offset + size, 1, 1 };

	ID3D11DeviceContext_UpdateSubresource(g_ctx, (ID3D11Resource *)b->buf,
					      0, &box, data, 0, 0);
}

/* --- shaders ------------------------------------------------------------ */
enum { V_READY, V_PENDING, V_FAILED };

typedef struct Variant {
	uint64_t key;
	void *sh; /* ID3D11VertexShader or ID3D11PixelShader */
	ID3DBlob *code; /* vertex: kept for input layouts */
	struct Variant *next;
	volatile LONG state;
	/* a compile job: the HLSL, until a worker has compiled it */
	struct Variant *job_next;
	char *src;
	size_t len;
	uint64_t ckey;
	uint32_t hash;
	int pixel, orphan;
} Variant;

struct G9Shader {
	uint32_t *tokens;
	uint32_t ntokens;
	SmInfo info;
	Variant *variants;
};

static int job_orphan(struct Variant *v);
static char g_cache_dir[1024];
static const char *g_dump_dir;
static uint32_t g_compiles, g_cache_hits;

G9Shader *g9_shader_create(const uint32_t *tokens, uint32_t ntokens)
{
	G9Shader *s = calloc(1, sizeof(*s));

	if (!sm_hlsl_info(tokens, ntokens, &s->info)) {
		free(s);
		return NULL;
	}
	s->tokens = malloc(ntokens * 4);
	memcpy(s->tokens, tokens, ntokens * 4);
	s->ntokens = ntokens;
	return s;
}

void g9_shader_destroy(G9Shader *s)
{
	if (!s)
		return;
	for (Variant *v = s->variants, *n; v; v = n) {
		n = v->next;
		if (job_orphan(v))
			continue;
		if (v->sh)
			IUnknown_Release((IUnknown *)v->sh);
		if (v->code)
			ID3D10Blob_Release(v->code);
		free(v);
	}
	free(s->tokens);
	free(s);
}

static ID3DBlob *blob_load(uint64_t key)
{
	if (!g_cache_dir[0])
		return NULL;
	char path[1200];

	snprintf(path, sizeof(path), "%s\\%016llx.dxbc", g_cache_dir,
		 (unsigned long long)key);
	size_t n = 0;
	unsigned char *b = plat_read_file(path, &n);

	if (!b)
		return NULL;
	ID3DBlob *blob = NULL;

	if (n > 0 && SUCCEEDED(D3DCreateBlob(n, &blob)))
		memcpy(ID3D10Blob_GetBufferPointer(blob), b, n);
	free(b);
	return blob;
}

static void blob_store(uint64_t key, ID3DBlob *blob)
{
	if (!g_cache_dir[0])
		return;
	char path[1200], tmp[1220];

	snprintf(path, sizeof(path), "%s\\%016llx.dxbc", g_cache_dir,
		 (unsigned long long)key);
	snprintf(tmp, sizeof(tmp), "%s.%lu", path, GetCurrentThreadId());
	FILE *f = fopen(tmp, "wb");

	if (!f)
		return;
	fwrite(ID3D10Blob_GetBufferPointer(blob), 1,
	       ID3D10Blob_GetBufferSize(blob), f);
	fclose(f);
	MoveFileExA(tmp, path, MOVEFILE_REPLACE_EXISTING);
}

#define HLSL_CAP (1u << 20)

/*
 * Compiles v->src (or loads it from the disk cache) and creates the shader.
 * Runs on a compile worker or, with XIV_D3D_SYNC=1, on the caller. The
 * device is free-threaded; the immediate context is not touched.
 */
static void build_variant(Variant *v, ID3DBlob *code)
{
	const char *target = v->pixel ? "ps_5_0" : "vs_5_0";

	if (code) {
		InterlockedIncrement((volatile LONG *)&g_cache_hits);
	} else {
		ID3DBlob *errs = NULL;
		HRESULT hr = D3DCompile(v->src, v->len, NULL, NULL, NULL,
					SM_HLSL_ENTRY, target,
					D3DCOMPILE_OPTIMIZATION_LEVEL3, 0,
					&code, &errs);

		InterlockedIncrement((volatile LONG *)&g_compiles);
		if (FAILED(hr)) {
			rt_log("[d3d11] shader %08x does not compile: %s\n",
			       v->hash,
			       errs ? (const char *)ID3D10Blob_GetBufferPointer(
					      errs) :
				      "?");
			if (errs)
				ID3D10Blob_Release(errs);
			InterlockedExchange(&v->state, V_FAILED);
			return;
		}
		if (errs)
			ID3D10Blob_Release(errs);
		blob_store(v->ckey, code);
	}
	const void *p = ID3D10Blob_GetBufferPointer(code);
	SIZE_T n = ID3D10Blob_GetBufferSize(code);
	HRESULT hr = v->pixel ? ID3D11Device_CreatePixelShader(
					g_dev, p, n, NULL,
					(ID3D11PixelShader **)&v->sh) :
				ID3D11Device_CreateVertexShader(
					g_dev, p, n, NULL,
					(ID3D11VertexShader **)&v->sh);
	if (FAILED(hr)) {
		rt_log("[d3d11] shader %08x: create failed %08lx\n", v->hash,
		       (unsigned long)hr);
		ID3D10Blob_Release(code);
		InterlockedExchange(&v->state, V_FAILED);
		return;
	}
	if (v->pixel)
		ID3D10Blob_Release(code);
	else
		v->code = code;
	InterlockedExchange(&v->state, V_READY);
}

/*
 * Compile workers. A new variant compiles in the background and its draws
 * are skipped until it is ready: a missing effect for a few frames rather
 * than a frozen game.
 */
static SRWLOCK g_job_lock = SRWLOCK_INIT;
static CONDITION_VARIABLE g_job_cv = CONDITION_VARIABLE_INIT;
static Variant *g_jobs, **g_jobs_tail = &g_jobs;
static int g_sync_compile, g_workers;

static void variant_free(Variant *v)
{
	if (v->sh)
		IUnknown_Release((IUnknown *)v->sh);
	if (v->code)
		ID3D10Blob_Release(v->code);
	free(v->src);
	free(v);
}

static DWORD WINAPI compile_worker(void *arg)
{
	(void)arg;
	SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
	for (;;) {
		AcquireSRWLockExclusive(&g_job_lock);
		while (!g_jobs)
			SleepConditionVariableSRW(&g_job_cv, &g_job_lock,
						  INFINITE, 0);
		Variant *v = g_jobs;

		g_jobs = v->job_next;
		if (!g_jobs)
			g_jobs_tail = &g_jobs;
		ReleaseSRWLockExclusive(&g_job_lock);
		build_variant(v, NULL);
		AcquireSRWLockExclusive(&g_job_lock);
		int orphan = v->orphan;

		free(v->src);
		v->src = NULL;
		ReleaseSRWLockExclusive(&g_job_lock);
		if (orphan)
			variant_free(v);
	}
	return 0;
}

/* A variant still compiling is left for its worker to free: 1 if so. */
static int job_orphan(Variant *v)
{
	int pending;

	AcquireSRWLockExclusive(&g_job_lock);
	pending = v->src != NULL;
	if (pending)
		v->orphan = 1;
	ReleaseSRWLockExclusive(&g_job_lock);
	return pending;
}

static void job_push(Variant *v)
{
	if (!g_workers) {
		unsigned n = plat_cpu_count() / 2;

		n = n < 1 ? 1 : n > 6 ? 6 : n;
		for (unsigned i = 0; i < n; ++i) {
			HANDLE h = CreateThread(NULL, 0, compile_worker, NULL,
						0, NULL);
			if (h)
				CloseHandle(h), g_workers++;
		}
		if (!g_workers) {
			build_variant(v, NULL);
			free(v->src), v->src = NULL;
			return;
		}
	}
	AcquireSRWLockExclusive(&g_job_lock);
	v->job_next = NULL;
	*g_jobs_tail = v;
	g_jobs_tail = &v->job_next;
	ReleaseSRWLockExclusive(&g_job_lock);
	WakeConditionVariable(&g_job_cv);
}

static Variant *variant(G9Shader *s, const SmOpts *o)
{
	uint64_t key = fnv64(o, sizeof(*o)) ^ ((uint64_t)s->info.hash << 32);

	for (Variant *v = s->variants; v; v = v->next)
		if (v->key == key)
			return v->state == V_READY ? v : NULL;
	PROF(P_SHADER);
	Variant *v = calloc(1, sizeof(*v));

	v->key = key;
	v->next = s->variants;
	v->hash = s->info.hash;
	v->pixel = s->info.pixel;
	v->state = V_PENDING;
	s->variants = v;
	char err[512] = "";
	char *src = malloc(HLSL_CAP);
	SmInfo info = s->info;
	size_t len = sm_hlsl_translate(s->tokens, s->ntokens, o, &info, src,
				       HLSL_CAP, err, sizeof(err));
	if (!len) {
		rt_log("[d3d11] shader %08x: %s\n", s->info.hash, err);
		free(src);
		v->state = V_FAILED;
		return NULL;
	}
	const char *target = v->pixel ? "ps_5_0" : "vs_5_0";

	v->ckey = fnv64(src, len) ^ fnv64(target, 6) ^
		  D3DCOMPILE_OPTIMIZATION_LEVEL3;
	if (g_dump_dir) {
		char path[1200];

		snprintf(path, sizeof(path), "%s/%08x_%016llx.%s.hlsl",
			 g_dump_dir, s->info.hash, (unsigned long long)key,
			 v->pixel ? "ps" : "vs");
		FILE *f = fopen(path, "wb");

		if (f) {
			fwrite(src, 1, len, f);
			fclose(f);
		}
	}
	ID3DBlob *code = blob_load(v->ckey);

	if (code || g_sync_compile) {
		v->src = src, v->len = len;
		build_variant(v, code);
		free(v->src), v->src = NULL;
		return v->state == V_READY ? v : NULL;
	}
	v->src = realloc(src, len + 1), v->len = len;
	job_push(v);
	return NULL;
}

/* --- state objects ------------------------------------------------------ */
static Cache g_blend_c, g_depth_c, g_rast_c, g_samp_c, g_layout_c;

typedef struct BlendKey {
	uint8_t blend, src, dst, op, src_a, dst_a, op_a, a2c;
	uint8_t mask[G9_MAX_RT];
} BlendKey;

static ID3D11BlendState *blend_state(const BlendKey *k)
{
	uint64_t h;
	ID3D11BlendState *s = cache_get(&g_blend_c, k, sizeof(*k), &h);

	if (s)
		return s;
	D3D11_BLEND_DESC d;

	memset(&d, 0, sizeof(d));
	d.IndependentBlendEnable = TRUE;
	d.AlphaToCoverageEnable = k->a2c;
	for (int i = 0; i < G9_MAX_RT; ++i) {
		D3D11_RENDER_TARGET_BLEND_DESC *r = &d.RenderTarget[i];

		r->BlendEnable = k->blend;
		r->SrcBlend = dx_blend(k->src, 0);
		r->DestBlend = dx_blend(k->dst, 0);
		r->BlendOp = k->op >= 1 && k->op <= 5 ? k->op : 1;
		r->SrcBlendAlpha = dx_blend(k->src_a, 1);
		r->DestBlendAlpha = dx_blend(k->dst_a, 1);
		r->BlendOpAlpha = k->op_a >= 1 && k->op_a <= 5 ? k->op_a : 1;
		r->RenderTargetWriteMask = k->mask[i] & 15;
	}
	ID3D11Device_CreateBlendState(g_dev, &d, &s);
	cache_put(&g_blend_c, k, sizeof(*k), h, s);
	return s;
}

typedef struct DepthKey {
	uint8_t z, zw, zf, st, two, sread, swrite;
	uint8_t f[4], cf[4];
} DepthKey;

static int cmp_func(uint32_t f)
{
	return f >= 1 && f <= 8 ? (int)f : 8;
}

static int stencil_op(uint32_t o)
{
	return o >= 1 && o <= 8 ? (int)o : 1;
}

static ID3D11DepthStencilState *depth_state(const DepthKey *k)
{
	uint64_t h;
	ID3D11DepthStencilState *s = cache_get(&g_depth_c, k, sizeof(*k), &h);

	if (s)
		return s;
	D3D11_DEPTH_STENCIL_DESC d;

	memset(&d, 0, sizeof(d));
	d.DepthEnable = k->z;
	d.DepthWriteMask = k->zw ? D3D11_DEPTH_WRITE_MASK_ALL :
				   D3D11_DEPTH_WRITE_MASK_ZERO;
	d.DepthFunc = cmp_func(k->zf);
	d.StencilEnable = k->st;
	d.StencilReadMask = k->sread;
	d.StencilWriteMask = k->swrite;
	d.FrontFace.StencilFailOp = stencil_op(k->f[0]);
	d.FrontFace.StencilDepthFailOp = stencil_op(k->f[1]);
	d.FrontFace.StencilPassOp = stencil_op(k->f[2]);
	d.FrontFace.StencilFunc = cmp_func(k->f[3]);
	d.BackFace = d.FrontFace;
	if (k->two) {
		d.BackFace.StencilFailOp = stencil_op(k->cf[0]);
		d.BackFace.StencilDepthFailOp = stencil_op(k->cf[1]);
		d.BackFace.StencilPassOp = stencil_op(k->cf[2]);
		d.BackFace.StencilFunc = cmp_func(k->cf[3]);
	}
	ID3D11Device_CreateDepthStencilState(g_dev, &d, &s);
	cache_put(&g_depth_c, k, sizeof(*k), h, s);
	return s;
}

typedef struct RastKey {
	uint8_t cull, fill, pad[2];
	int32_t bias;
	float slope;
} RastKey;

static ID3D11RasterizerState *rast_state(const RastKey *k)
{
	uint64_t h;
	ID3D11RasterizerState *s = cache_get(&g_rast_c, k, sizeof(*k), &h);

	if (s)
		return s;
	D3D11_RASTERIZER_DESC d;

	memset(&d, 0, sizeof(d));
	d.FillMode = k->fill ? D3D11_FILL_WIREFRAME : D3D11_FILL_SOLID;
	/* D3D9's front faces are clockwise, as D3D11's by default */
	d.CullMode = k->cull == 2 ? D3D11_CULL_FRONT :
		     k->cull == 3 ? D3D11_CULL_BACK :
				    D3D11_CULL_NONE;
	d.DepthBias = k->bias;
	d.SlopeScaledDepthBias = k->slope;
	d.DepthClipEnable = TRUE;
	d.ScissorEnable = TRUE;
	ID3D11Device_CreateRasterizerState(g_dev, &d, &s);
	cache_put(&g_rast_c, k, sizeof(*k), h, s);
	return s;
}

typedef struct SampKey {
	G9Sampler s;
	uint8_t compare, pad[3];
} SampKey;

static ID3D11SamplerState *sampler_state(const G9Sampler *gs, int compare)
{
	SampKey k;

	memset(&k, 0, sizeof(k));
	k.s = *gs;
	k.s.srgb = 0;
	k.s.lod_bias = 0; /* the shader applies it (SmAux) */
	k.compare = (uint8_t)compare;
	uint64_t h;
	ID3D11SamplerState *s = cache_get(&g_samp_c, &k, sizeof(k), &h);

	if (s)
		return s;
	D3D11_SAMPLER_DESC d;

	memset(&d, 0, sizeof(d));
	int aniso = gs->mag == 3 || gs->min == 3;
	int mag = gs->mag >= 2, min = gs->min >= 2, mip = gs->mip == 2;

	if (aniso && gs->max_aniso > 1)
		d.Filter = D3D11_FILTER_ANISOTROPIC;
	else
		d.Filter = (D3D11_FILTER)((min ? 0x10 : 0) | (mag ? 0x4 : 0) |
					  (mip ? 0x1 : 0));
	if (compare)
		d.Filter = (D3D11_FILTER)(d.Filter | 0x80);
	d.AddressU = gs->addr_u >= 1 && gs->addr_u <= 5 ? gs->addr_u : 1;
	d.AddressV = gs->addr_v >= 1 && gs->addr_v <= 5 ? gs->addr_v : 1;
	d.AddressW = gs->addr_w >= 1 && gs->addr_w <= 5 ? gs->addr_w : 1;
	d.MaxAnisotropy = gs->max_aniso < 1 ? 1 :
			  gs->max_aniso > 16 ? 16 :
					       gs->max_aniso;
	d.ComparisonFunc = compare ? D3D11_COMPARISON_LESS_EQUAL :
				     D3D11_COMPARISON_NEVER;
	uint32_t b = gs->border;

	d.BorderColor[0] = ((b >> 16) & 255) / 255.0f;
	d.BorderColor[1] = ((b >> 8) & 255) / 255.0f;
	d.BorderColor[2] = (b & 255) / 255.0f;
	d.BorderColor[3] = (b >> 24) / 255.0f;
	/* MAXMIPLEVEL: the largest level used. MIPFILTER NONE: only it. */
	d.MinLOD = (float)gs->max_level;
	d.MaxLOD = gs->mip ? D3D11_FLOAT32_MAX : (float)gs->max_level;
	ID3D11Device_CreateSamplerState(g_dev, &d, &s);
	cache_put(&g_samp_c, &k, sizeof(k), h, s);
	return s;
}

/* --- rings: client vertices and indices, and constants ------------------ */
/*
 * A dynamic buffer filled front to back. Wrapping discards it, and every
 * earlier offset then points at fresh memory: a binding made before a wrap
 * must not be reused after it.
 */
typedef struct Ring {
	ID3D11Buffer *buf;
	uint32_t size, used, wraps;
} Ring;

static Ring g_vring, g_cring;

#define VRING_SIZE (32u << 20)
#define CRING_SIZE (16u << 20)

static int ring_new(Ring *r, uint32_t size, UINT bind)
{
	D3D11_BUFFER_DESC d = { size,	 D3D11_USAGE_DYNAMIC,
				bind,	 D3D11_CPU_ACCESS_WRITE,
				0,	 0 };

	r->size = size;
	r->used = size; /* the first map discards */
	return SUCCEEDED(ID3D11Device_CreateBuffer(g_dev, &d, NULL, &r->buf));
}

/* n bytes at a multiple of align, copied from src; the offset, or ~0u */
static uint32_t ring_put(Ring *r, const void *src, uint32_t n, uint32_t align)
{
	uint32_t at = (r->used + align - 1) / align * align;
	D3D11_MAP how = D3D11_MAP_WRITE_NO_OVERWRITE;

	if (n > r->size)
		return ~0u;
	if (at + n > r->size)
		at = 0, how = D3D11_MAP_WRITE_DISCARD, r->wraps++;
	D3D11_MAPPED_SUBRESOURCE m;

	if (FAILED(ID3D11DeviceContext_Map(g_ctx, (ID3D11Resource *)r->buf, 0,
					   how, 0, &m)))
		return ~0u;
	memcpy((uint8_t *)m.pData + at, src, n);
	ID3D11DeviceContext_Unmap(g_ctx, (ID3D11Resource *)r->buf, 0);
	r->used = at + n;
	return at;
}

/* Wraps now unless n more bytes fit, so one draw's puts share a pass. */
static void ring_reserve(Ring *r, uint32_t n)
{
	if ((r->used + 255) / 256 * 256 + n > r->size)
		r->used = r->size;
}

/* Constants without offsets (no D3D11.1): a buffer per stage, discarded. */
static ID3D11Buffer *g_cb_plain[3];

/* --- bound state -------------------------------------------------------- */
static G9Tex *g_rt[G9_MAX_RT];
static uint8_t g_rt_face[G9_MAX_RT], g_rt_level[G9_MAX_RT];
static G9Tex *g_ds;
static int g_targets_dirty = 1;

/*
 * XIV_D3D_SKIPLOG=3 logs each frame's passes: every target change with its
 * size and the draws it got, clears (c) and copies (S).
 */
static char g_trace[16384];
static size_t g_tn;
static uint32_t g_seg_draws;
static int g_tracing = -1;

static void trace(const char *fmt, ...)
{
	va_list ap;

	if (g_tracing < 0) {
		const char *e = getenv("XIV_D3D_SKIPLOG");

		g_tracing = e && atoi(e) == 3;
	}
	if (!g_tracing || g_tn >= sizeof(g_trace) - 64)
		return;
	va_start(ap, fmt);
	int n = vsnprintf(g_trace + g_tn, sizeof(g_trace) - g_tn, fmt, ap);

	va_end(ap);
	if (n > 0)
		g_tn += (size_t)n;
}

static void trace_targets(void)
{
	G9Tex *t = g_rt[0];

	trace(":%u T%ux%u/%u%s%s", g_seg_draws, t ? t->w : 0, t ? t->h : 0,
	      t ? t->fmt : 0, t && t->samples > 1 ? "m" : "",
	      g_ds ? "d" : "");
	g_seg_draws = 0;
}

static struct {
	ID3D11BlendState *blend;
	ID3D11DepthStencilState *depth;
	ID3D11RasterizerState *rast;
	ID3D11InputLayout *layout;
	ID3D11VertexShader *vs;
	ID3D11PixelShader *ps;
	uint32_t sref, bf, topo;
	ID3D11ShaderResourceView *srv[G9_SAMPLERS];
	ID3D11SamplerState *samp[G9_SAMPLERS];
	ID3D11Buffer *vb[G9_MAX_STREAMS + 1];
	UINT voff[G9_MAX_STREAMS + 1], vstride[G9_MAX_STREAMS + 1];
	ID3D11Buffer *ib;
	UINT ioff;
	DXGI_FORMAT ifmt;
	D3D11_VIEWPORT vp;
	D3D11_RECT sc;
	uint32_t coff[3], cwrap[3];
	ID3D11Buffer *cbuf[3];
	int ro_depth; /* the depth view bound read-only */
	uint8_t cache[3][4416]; /* the last constants of each kind */
	uint32_t clen[3];
	int valid;
} g_b;

static void forget_tex(G9Tex *t)
{
	int hit = 0;

	for (int i = 0; i < G9_MAX_RT; ++i)
		if (g_rt[i] == t)
			g_rt[i] = NULL, hit = 1;
	if (g_ds == t)
		g_ds = NULL, hit = 1;
	if (hit) {
		ID3D11DeviceContext_OMSetRenderTargets(g_ctx, 0, NULL, NULL);
		g_targets_dirty = 1;
	}
	for (int i = 0; i < G9_SAMPLERS; ++i)
		if (g_b.srv[i] && (g_b.srv[i] == t->srv ||
				   g_b.srv[i] == t->srv_srgb)) {
			ID3D11ShaderResourceView *none = NULL;

			if (i < G9_PS_SAMPLERS)
				ID3D11DeviceContext_PSSetShaderResources(
					g_ctx, i, 1, &none);
			else
				ID3D11DeviceContext_VSSetShaderResources(
					g_ctx, i - G9_PS_SAMPLERS, 1, &none);
			g_b.srv[i] = NULL;
		}
}

static void forget_buf(G9Buf *b)
{
	for (int s = 0; s <= G9_MAX_STREAMS; ++s)
		if (g_b.vb[s] == b->buf)
			g_b.vb[s] = NULL;
	if (g_b.ib == b->buf)
		g_b.ib = NULL;
}

static void unbind_srvs(void)
{
	ID3D11ShaderResourceView *none[G9_PS_SAMPLERS] = { 0 };

	ID3D11DeviceContext_PSSetShaderResources(g_ctx, 0, G9_PS_SAMPLERS,
						 none);
	ID3D11DeviceContext_VSSetShaderResources(g_ctx, 0, G9_VS_SAMPLERS,
						 none);
	memset(g_b.srv, 0, sizeof(g_b.srv));
}

void g9_set_targets(G9Tex *const color[G9_MAX_RT],
		    const uint8_t face[G9_MAX_RT],
		    const uint8_t level[G9_MAX_RT], G9Tex *depth)
{
	PROF(P_TARGETS);

	int same = depth == g_ds;

	for (int i = 0; i < G9_MAX_RT; ++i)
		same &= color[i] == g_rt[i] &&
			(!color[i] || (face[i] == g_rt_face[i] &&
				       level[i] == g_rt_level[i]));
	if (same)
		return;
	for (int i = 0; i < G9_MAX_RT; ++i)
		g_rt[i] = color[i], g_rt_face[i] = face[i],
		g_rt_level[i] = level[i];
	g_ds = depth;
	g_targets_dirty = 1;
	trace_targets();
}

static int g_srgb_write;

/* Binds the targets; ro: the depth view read-only (a draw samples it). */
static void bind_targets(int srgb, int ro)
{
	if (!g_targets_dirty && srgb == g_srgb_write && ro == g_b.ro_depth)
		return;
	ID3D11RenderTargetView *v[G9_MAX_RT] = { 0 };
	UINT n = 0;

	for (int i = 0; i < G9_MAX_RT; ++i)
		if (g_rt[i]) {
			v[i] = rtv_of(g_rt[i], g_rt_face[i], g_rt_level[i],
				      srgb);
			n = i + 1;
		}
	if (getenv("XIV_D3D_TARGETLOG")) {
		static uint64_t seen[256];
		static int nseen;
		uint32_t rs = g_rt[0] ? g_rt[0]->samples : 0,
			 ds = g_ds ? g_ds->samples : 0;
		uint64_t key = fnv64(&g_rt[0], sizeof(g_rt[0])) ^
			       (fnv64(&g_ds, sizeof(g_ds)) << 1);
		int known = 0;

		for (int i = 0; i < nseen && !known; ++i)
			known = seen[i] == key;
		if (!known && nseen < 256) {
			seen[nseen++] = key;
			rt_log("[d3d11] targets: rt0 %ux%u fmt %u x%u, rt1 %s, depth %ux%u fmt %u x%u%s\n",
			       g_rt[0] ? g_rt[0]->w : 0,
			       g_rt[0] ? g_rt[0]->h : 0,
			       g_rt[0] ? g_rt[0]->fmt : 0, rs,
			       g_rt[1] ? "yes" : "no", g_ds ? g_ds->w : 0,
			       g_ds ? g_ds->h : 0, g_ds ? g_ds->fmt : 0, ds,
			       rs && ds && rs != ds ? "  MISMATCH" : "");
		}
	}
	/* a texture becoming a target leaves the shader stages first */
	unbind_srvs();
	ID3D11DeviceContext_OMSetRenderTargets(g_ctx, n, v,
					       g_ds ? dsv_of(g_ds, ro) : NULL);
	g_targets_dirty = 0;
	g_srgb_write = srgb;
	g_b.ro_depth = ro;
}

static void target_size(uint32_t *w, uint32_t *h)
{
	uint32_t d;

	for (int i = 0; i < G9_MAX_RT; ++i)
		if (g_rt[i]) {
			level_dims(g_rt[i], g_rt_level[i], w, h, &d);
			return;
		}
	if (g_ds) {
		*w = g_ds->w, *h = g_ds->h;
		return;
	}
	*w = *h = 1;
}

static void set_viewport(const D3D11_VIEWPORT *vp)
{
	if (!g_b.valid || memcmp(vp, &g_b.vp, sizeof(*vp))) {
		ID3D11DeviceContext_RSSetViewports(g_ctx, 1, vp);
		g_b.vp = *vp;
	}
}

static void set_scissor(const D3D11_RECT *r)
{
	if (!g_b.valid || memcmp(r, &g_b.sc, sizeof(*r))) {
		ID3D11DeviceContext_RSSetScissorRects(g_ctx, 1, r);
		g_b.sc = *r;
	}
}

/* --- utility drawing: clears of parts, scaled copies, the present ------- */
static const char UTIL_HLSL[] =
	"cbuffer U : register(b0) { float4 rect; float4 uv; float4 color;"
	" float4 z; };\n"
	"struct O { float4 p : SV_Position; float2 t : TEXCOORD0; };\n"
	"O vs(uint id : SV_VertexID) {\n"
	"  float2 q = float2(id & 1, id >> 1); O o;\n"
	"  o.p = float4(lerp(rect.xy, rect.zw, q), z.x, 1);\n"
	"  o.t = lerp(uv.xy, uv.zw, q); return o; }\n"
	"Texture2D T : register(t0); SamplerState S : register(s0);\n"
	"float4 blit(O i) : SV_Target { return T.SampleLevel(S, i.t, 0); }\n"
	"float4 fill(O i) : SV_Target { return color; }\n"
	"float4 opaque(O i) : SV_Target\n"
	"{ return float4(T.SampleLevel(S, i.t, 0).rgb, 1); }\n";

static ID3D11VertexShader *g_util_vs;
static ID3D11PixelShader *g_util_blit, *g_util_fill, *g_util_opaque;
static ID3D11Buffer *g_util_cb;
static ID3D11SamplerState *g_point, *g_linear;
static ID3D11Buffer *g_default_attr;
static ID3D11ShaderResourceView *g_dummy_srv[3];

static ID3DBlob *compile_util(const char *entry, const char *target)
{
	ID3DBlob *code = NULL, *errs = NULL;

	if (FAILED(D3DCompile(UTIL_HLSL, sizeof(UTIL_HLSL) - 1, "util", NULL,
			      NULL, entry, target,
			      D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &code,
			      &errs))) {
		rt_log("[d3d11] utility shader %s: %s\n", entry,
		       errs ? (const char *)ID3D10Blob_GetBufferPointer(errs) :
			      "?");
		code = NULL;
	}
	if (errs)
		ID3D10Blob_Release(errs);
	return code;
}

static int util_init(void)
{
	ID3DBlob *b = compile_util("vs", "vs_5_0");

	if (!b)
		return 0;
	ID3D11Device_CreateVertexShader(g_dev, ID3D10Blob_GetBufferPointer(b),
					ID3D10Blob_GetBufferSize(b), NULL,
					&g_util_vs);
	ID3D10Blob_Release(b);
	const char *ps[3] = { "blit", "fill", "opaque" };
	ID3D11PixelShader **out[3] = { &g_util_blit, &g_util_fill,
				       &g_util_opaque };

	for (int i = 0; i < 3; ++i) {
		b = compile_util(ps[i], "ps_5_0");
		if (!b)
			return 0;
		ID3D11Device_CreatePixelShader(
			g_dev, ID3D10Blob_GetBufferPointer(b),
			ID3D10Blob_GetBufferSize(b), NULL, out[i]);
		ID3D10Blob_Release(b);
	}
	D3D11_BUFFER_DESC cd = { 64,	 D3D11_USAGE_DYNAMIC,
				 D3D11_BIND_CONSTANT_BUFFER,
				 D3D11_CPU_ACCESS_WRITE,
				 0,	 0 };
	ID3D11Device_CreateBuffer(g_dev, &cd, NULL, &g_util_cb);
	D3D11_SAMPLER_DESC sd;

	memset(&sd, 0, sizeof(sd));
	sd.Filter = D3D11_FILTER_MIN_MAG_MIP_POINT;
	sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
	sd.MaxLOD = D3D11_FLOAT32_MAX;
	ID3D11Device_CreateSamplerState(g_dev, &sd, &g_point);
	sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
	ID3D11Device_CreateSamplerState(g_dev, &sd, &g_linear);
	/* (0, 0, 0, 1) for vertex inputs nothing supplies */
	float zero[4] = { 0, 0, 0, 1 };
	D3D11_BUFFER_DESC vd = { 16, D3D11_USAGE_IMMUTABLE,
				 D3D11_BIND_VERTEX_BUFFER, 0, 0, 0 };
	D3D11_SUBRESOURCE_DATA init = { zero, 0, 0 };

	ID3D11Device_CreateBuffer(g_dev, &vd, &init, &g_default_attr);
	/* black stand-ins for samplers with nothing usable bound */
	for (int i = 0; i < 3; ++i) {
		G9Tex *t = g9_tex_create(i == 1 ? G9_TEX_CUBE :
					 i == 2 ? G9_TEX_3D :
						  G9_TEX_2D,
					 F_A8R8G8B8, 1, 1, 1, 1, G9_USE_SAMPLE);
		uint32_t black = 0;

		if (!t)
			return 0;
		for (uint32_t f = 0; f < t->layers; ++f)
			g9_tex_upload(t, f, 0, 0, 0, 0, 1, 1, 1, &black, 4, 4);
		g_dummy_srv[i] = t->srv;
	}
	return 1;
}

/*
 * One quad: rect in pixels of a w x h target, uv the source rectangle (0-1).
 * The caller has bound the targets and the blend, depth and raster states.
 */
static void util_quad(ID3D11PixelShader *ps, uint32_t w, uint32_t h,
		      const float rect[4], const float uv[4],
		      const float color[4], float z,
		      ID3D11ShaderResourceView *srv, ID3D11SamplerState *samp)
{
	float u[16] = {
		rect[0] / w * 2 - 1,	 1 - rect[1] / h * 2,
		rect[2] / w * 2 - 1,	 1 - rect[3] / h * 2,
		uv ? uv[0] : 0,		 uv ? uv[1] : 0,
		uv ? uv[2] : 1,		 uv ? uv[3] : 1,
		color ? color[0] : 0,	 color ? color[1] : 0,
		color ? color[2] : 0,	 color ? color[3] : 0,
		z,			 0,
		0,			 0,
	};
	D3D11_MAPPED_SUBRESOURCE m;

	if (FAILED(ID3D11DeviceContext_Map(g_ctx,
					   (ID3D11Resource *)g_util_cb, 0,
					   D3D11_MAP_WRITE_DISCARD, 0, &m)))
		return;
	memcpy(m.pData, u, sizeof(u));
	ID3D11DeviceContext_Unmap(g_ctx, (ID3D11Resource *)g_util_cb, 0);
	D3D11_VIEWPORT vp = { 0, 0, (float)w, (float)h, 0, 1 };
	D3D11_RECT sc = { 0, 0, (LONG)w, (LONG)h };

	set_viewport(&vp);
	set_scissor(&sc);
	ID3D11DeviceContext_IASetInputLayout(g_ctx, NULL);
	ID3D11DeviceContext_IASetPrimitiveTopology(
		g_ctx, D3D11_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
	ID3D11DeviceContext_VSSetShader(g_ctx, g_util_vs, NULL, 0);
	ID3D11DeviceContext_PSSetShader(g_ctx, ps, NULL, 0);
	ID3D11DeviceContext_VSSetConstantBuffers(g_ctx, 0, 1, &g_util_cb);
	ID3D11DeviceContext_PSSetConstantBuffers(g_ctx, 0, 1, &g_util_cb);
	if (srv) {
		ID3D11DeviceContext_PSSetShaderResources(g_ctx, 0, 1, &srv);
		ID3D11DeviceContext_PSSetSamplers(g_ctx, 0, 1, &samp);
	}
	ID3D11DeviceContext_Draw(g_ctx, 4, 0);
	/* everything this touched is bound again by the next draw */
	g_b.layout = NULL, g_b.vs = NULL, g_b.ps = NULL, g_b.topo = 0;
	g_b.srv[0] = NULL, g_b.samp[0] = NULL;
	g_b.cbuf[0] = g_b.cbuf[1] = g_b.cbuf[2] = NULL;
	g_b.blend = NULL, g_b.depth = NULL, g_b.rast = NULL;
}

/* XIV_D3D_SKIPLOG=2 also logs every frame's draws, clears and copies */
static uint32_t g_fdraw, g_fclear, g_fcopy;

/* --- clears ------------------------------------------------------------- */
static void clear_rt(int i, const float col[4])
{
	ID3D11RenderTargetView *v =
		rtv_of(g_rt[i], g_rt_face[i], g_rt_level[i], 0);

	ID3D11DeviceContext_ClearRenderTargetView(g_ctx, v, col);
}

void g9_clear(uint32_t nrects, const int32_t *rects, uint32_t flags,
	      uint32_t color, float z, uint32_t stencil, const G9Viewport *vp,
	      const int32_t *scissor)
{
	PROF(P_CLEAR);

	g_fclear++;
	trace(" c%u", flags);
	if (!g_dev)
		return;
	if (!g_ds)
		flags &= 1;
	else if (!g_ds->f.stencil)
		flags &= 3;
	if (!flags)
		return;
	uint32_t tw, th;

	target_size(&tw, &th);
	float col[4] = { ((color >> 16) & 255) / 255.0f,
			 ((color >> 8) & 255) / 255.0f, (color & 255) / 255.0f,
			 (color >> 24) / 255.0f };
	int whole = !nrects && vp->x == 0 && vp->y == 0 && vp->w >= tw &&
		    vp->h >= th && !scissor;

	bind_targets(0, 0);
	if (whole) {
		if (flags & 1)
			for (int i = 0; i < G9_MAX_RT; ++i)
				if (g_rt[i])
					clear_rt(i, col);
		if ((flags & 6) && g_ds)
			ID3D11DeviceContext_ClearDepthStencilView(
				g_ctx, dsv_of(g_ds, 0),
				((flags & 2) ? D3D11_CLEAR_DEPTH : 0) |
					((flags & 4) ? D3D11_CLEAR_STENCIL :
						       0),
				z, (UINT8)stencil);
		return;
	}
	/* parts: quads inside the viewport and scissor */
	BlendKey bk;

	memset(&bk, 0, sizeof(bk));
	for (int i = 0; i < G9_MAX_RT; ++i)
		bk.mask[i] = (flags & 1) ? 15 : 0;
	bk.src = bk.src_a = 2, bk.dst = bk.dst_a = 1, bk.op = bk.op_a = 1;
	DepthKey dk;

	memset(&dk, 0, sizeof(dk));
	dk.z = (flags & 2) != 0, dk.zw = dk.z, dk.zf = 8;
	dk.st = (flags & 4) != 0, dk.sread = 0xFF, dk.swrite = 0xFF;
	dk.f[0] = dk.f[1] = dk.f[2] = 3, dk.f[3] = 8; /* REPLACE, ALWAYS */
	RastKey rk;

	memset(&rk, 0, sizeof(rk));
	rk.cull = 1;
	float bf[4] = { 0, 0, 0, 0 };

	ID3D11DeviceContext_OMSetBlendState(g_ctx, blend_state(&bk), bf,
					    0xFFFFFFFF);
	ID3D11DeviceContext_OMSetDepthStencilState(g_ctx, depth_state(&dk),
						   stencil & 0xFF);
	ID3D11DeviceContext_RSSetState(g_ctx, rast_state(&rk));
	int32_t one[4] = { (int32_t)vp->x, (int32_t)vp->y,
			   (int32_t)(vp->x + vp->w), (int32_t)(vp->y + vp->h) };
	const int32_t *rs = nrects ? rects : one;
	uint32_t n = nrects ? nrects : 1;

	for (uint32_t i = 0; i < n; ++i) {
		int32_t l = rs[4 * i], t = rs[4 * i + 1], r = rs[4 * i + 2],
			b = rs[4 * i + 3];

		l = l > (int32_t)vp->x ? l : (int32_t)vp->x;
		t = t > (int32_t)vp->y ? t : (int32_t)vp->y;
		r = r < (int32_t)(vp->x + vp->w) ? r : (int32_t)(vp->x + vp->w);
		b = b < (int32_t)(vp->y + vp->h) ? b : (int32_t)(vp->y + vp->h);
		if (scissor) {
			l = l > scissor[0] ? l : scissor[0];
			t = t > scissor[1] ? t : scissor[1];
			r = r < scissor[2] ? r : scissor[2];
			b = b < scissor[3] ? b : scissor[3];
		}
		l = l > 0 ? l : 0, t = t > 0 ? t : 0;
		r = r < (int32_t)tw ? r : (int32_t)tw;
		b = b < (int32_t)th ? b : (int32_t)th;
		if (r <= l || b <= t)
			continue;
		float rect[4] = { (float)l, (float)t, (float)r, (float)b };

		util_quad(g_util_fill, tw, th, rect, NULL, col, z, NULL, NULL);
	}
}

/* --- StretchRect and ColorFill ------------------------------------------ */
void g9_stretch(G9Tex *src, uint32_t sface, uint32_t slevel,
		const int32_t sr[4], G9Tex *dst, uint32_t dface,
		uint32_t dlevel, const int32_t dr[4], int linear)
{
	PROF(P_STRETCH);
	g_fcopy++;
	if (src && dst)
		trace(" S%ux%u>%ux%u", src->w, src->h, dst->w, dst->h);

	if (!src || !dst || !g_dev || slevel >= src->levels ||
	    dlevel >= dst->levels)
		return;
	if (getenv("XIV_D3D_TARGETLOG") && (src->samples > 1 || dst->samples > 1)) {
		static uint64_t seen[64];
		static int nseen;
		uint64_t key = fnv64(&src, sizeof(src)) ^
			       (fnv64(&dst, sizeof(dst)) << 1);
		int known = 0;

		for (int i = 0; i < nseen && !known; ++i)
			known = seen[i] == key;
		if (!known && nseen < 64) {
			seen[nseen++] = key;
			rt_log("[d3d11] stretch: %ux%u fmt %u x%u -> %ux%u fmt %u x%u, rects %d %d\n",
			       src->w, src->h, src->fmt, src->samples, dst->w,
			       dst->h, dst->fmt, dst->samples, !!sr, !!dr);
		}
	}
	uint32_t sw, sh, sd, dw, dh, dd;

	level_dims(src, slevel, &sw, &sh, &sd);
	level_dims(dst, dlevel, &dw, &dh, &dd);
	int32_t s[4] = { 0, 0, (int32_t)sw, (int32_t)sh },
		d[4] = { 0, 0, (int32_t)dw, (int32_t)dh };

	if (sr)
		memcpy(s, sr, sizeof(s));
	if (dr)
		memcpy(d, dr, sizeof(d));
	/* a surface into itself: only from its resolve */
	if (src == dst && slevel == dlevel && sface == dface &&
	    (src->samples < 2 || !memcmp(s, d, sizeof(s))))
		return;
	int same_size = s[2] - s[0] == d[2] - d[0] &&
			s[3] - s[1] == d[3] - d[1];
	/*
	 * Multisampled surfaces copy only whole and only to their like.
	 * Anything else reads the source's resolve, and a multisampled
	 * destination is drawn into.
	 */
	if (src->samples > 1 || dst->samples > 1) {
		if (src->samples == dst->samples && same_size &&
		    src->f.res == dst->f.res && sw == dw && sh == dh && !s[0] &&
		    !s[1] && !d[0] && !d[1] && s[2] == (int32_t)sw &&
		    s[3] == (int32_t)sh) {
			ID3D11DeviceContext_CopyResource(g_ctx, dst->res,
							 src->res);
			return;
		}
		if (src->samples > 1 && !(src = resolve(src)))
			return;
		if (src->f.depth || dst->f.depth)
			return;
	}
	if (dst->samples < 2 && same_size && src->f.res == dst->f.res) {
		if (src->f.depth) {
			/* depth copies are whole subresources only */
			if (s[0] || s[1] || d[0] || d[1] ||
			    s[2] != (int32_t)sw || s[3] != (int32_t)sh ||
			    sw != dw || sh != dh)
				return;
			ID3D11DeviceContext_CopySubresourceRegion(
				g_ctx, dst->res, subres(dst, dface, dlevel), 0,
				0, 0, src->res, subres(src, sface, slevel),
				NULL);
			return;
		}
		D3D11_BOX box = { (UINT)s[0], (UINT)s[1], 0,
				  (UINT)s[2], (UINT)s[3], 1 };

		ID3D11DeviceContext_CopySubresourceRegion(
			g_ctx, dst->res, subres(dst, dface, dlevel),
			(UINT)d[0], (UINT)d[1], 0, src->res,
			subres(src, sface, slevel), &box);
		return;
	}
	if (src->f.depth || dst->f.depth || src->f.block ||
	    !dst->f.rtv || src->type == G9_TEX_3D) {
		static int told;

		if (!told++)
			rt_log("[d3d11] StretchRect from format %08x to %08x: not drawn\n",
			       src->fmt, dst->fmt);
		return;
	}
	/* scaled or converted: a quad sampling a view of the one level */
	D3D11_SHADER_RESOURCE_VIEW_DESC vd;
	ID3D11ShaderResourceView *v = NULL;
	ID3D11Resource *from = src->res;
	ID3D11Texture2D *face = NULL;

	memset(&vd, 0, sizeof(vd));
	vd.Format = src->f.srv;
	vd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
	vd.Texture2D.MostDetailedMip = slevel;
	vd.Texture2D.MipLevels = 1;
	if (src->type == G9_TEX_CUBE) {
		/* the blit shader reads a 2D texture: copy the face out */
		D3D11_TEXTURE2D_DESC td;

		memset(&td, 0, sizeof(td));
		td.Width = sw, td.Height = sh;
		td.MipLevels = td.ArraySize = 1;
		td.Format = src->f.res;
		td.SampleDesc.Count = 1;
		td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
		if (FAILED(ID3D11Device_CreateTexture2D(g_dev, &td, NULL,
							&face)))
			return;
		ID3D11DeviceContext_CopySubresourceRegion(
			g_ctx, (ID3D11Resource *)face, 0, 0, 0, 0, src->res,
			subres(src, sface, slevel), NULL);
		from = (ID3D11Resource *)face;
		vd.Texture2D.MostDetailedMip = 0;
	}
	HRESULT hr = ID3D11Device_CreateShaderResourceView(g_dev, from, &vd,
							   &v);
	if (face)
		ID3D11Texture2D_Release(face);
	if (FAILED(hr))
		return;
	G9Tex *save_rt[G9_MAX_RT], *save_ds = g_ds;
	uint8_t save_face[G9_MAX_RT], save_level[G9_MAX_RT];

	memcpy(save_rt, g_rt, sizeof(save_rt));
	memcpy(save_face, g_rt_face, sizeof(save_face));
	memcpy(save_level, g_rt_level, sizeof(save_level));
	G9Tex *one[G9_MAX_RT] = { dst };
	uint8_t f[G9_MAX_RT] = { (uint8_t)dface }, l[G9_MAX_RT] = {
		(uint8_t)dlevel
	};

	g9_set_targets(one, f, l, NULL);
	bind_targets(0, 0);
	BlendKey bk;

	memset(&bk, 0, sizeof(bk));
	bk.mask[0] = 15, bk.src = bk.src_a = 2, bk.dst = bk.dst_a = 1;
	bk.op = bk.op_a = 1;
	DepthKey dk;

	memset(&dk, 0, sizeof(dk));
	dk.zf = 8;
	RastKey rk;

	memset(&rk, 0, sizeof(rk));
	rk.cull = 1;
	float bf[4] = { 0 };

	ID3D11DeviceContext_OMSetBlendState(g_ctx, blend_state(&bk), bf,
					    0xFFFFFFFF);
	ID3D11DeviceContext_OMSetDepthStencilState(g_ctx, depth_state(&dk), 0);
	ID3D11DeviceContext_RSSetState(g_ctx, rast_state(&rk));
	float rect[4] = { (float)d[0], (float)d[1], (float)d[2], (float)d[3] };
	float uv[4] = { (float)s[0] / sw, (float)s[1] / sh, (float)s[2] / sw,
			(float)s[3] / sh };

	util_quad(g_util_blit, dw, dh, rect, uv, NULL, 0, v,
		  linear ? g_linear : g_point);
	ID3D11ShaderResourceView *none = NULL;

	ID3D11DeviceContext_PSSetShaderResources(g_ctx, 0, 1, &none);
	ID3D11ShaderResourceView_Release(v);
	g9_set_targets(save_rt, save_face, save_level, save_ds);
}

void g9_fill(G9Tex *t, uint32_t face, uint32_t level, const int32_t rect[4],
	     uint32_t color)
{
	PROF(P_CLEAR);

	if (!t || !g_dev || !t->f.rtv || t->f.depth)
		return;
	G9Tex *save_rt[G9_MAX_RT], *save_ds = g_ds;
	uint8_t save_face[G9_MAX_RT], save_level[G9_MAX_RT];

	memcpy(save_rt, g_rt, sizeof(save_rt));
	memcpy(save_face, g_rt_face, sizeof(save_face));
	memcpy(save_level, g_rt_level, sizeof(save_level));
	G9Tex *one[G9_MAX_RT] = { t };
	uint8_t f[G9_MAX_RT] = { (uint8_t)face }, l[G9_MAX_RT] = {
		(uint8_t)level
	};

	g9_set_targets(one, f, l, NULL);
	uint32_t w, h, d;

	level_dims(t, level, &w, &h, &d);
	G9Viewport vp = { 0, 0, w, h, 0, 1 };

	g9_clear(rect ? 1 : 0, rect, 1, color, 0, 0, &vp, NULL);
	g9_set_targets(save_rt, save_face, save_level, save_ds);
}

/* --- draws -------------------------------------------------------------- */
typedef struct LayoutKey {
	/* the shader's source hash, not its address: addresses get reused */
	uint64_t vs;
	struct {
		uint8_t used, slot, inst, pad;
		uint16_t fmt, offset;
	} attr[16];
} LayoutKey;

static ID3D11InputLayout *input_layout(const LayoutKey *k, const Variant *vv,
				       const SmInfo *vi)
{
	uint64_t h;
	ID3D11InputLayout *l = cache_get(&g_layout_c, k, sizeof(*k), &h);

	if (l)
		return l;
	D3D11_INPUT_ELEMENT_DESC e[16];
	UINT n = 0;

	for (uint32_t i = 0; i < vi->nin; ++i) {
		uint32_t reg = vi->in[i].reg & 15;

		if (!k->attr[reg].used)
			continue;
		e[n].SemanticName = sm_hlsl_semantic(vi->in[i].usage);
		e[n].SemanticIndex = vi->in[i].index;
		e[n].Format = k->attr[reg].fmt;
		e[n].InputSlot = k->attr[reg].slot;
		e[n].AlignedByteOffset = k->attr[reg].offset;
		e[n].InputSlotClass = k->attr[reg].inst ?
					      D3D11_INPUT_PER_INSTANCE_DATA :
					      D3D11_INPUT_PER_VERTEX_DATA;
		e[n].InstanceDataStepRate = k->attr[reg].inst;
		n++;
	}
	HRESULT hr = ID3D11Device_CreateInputLayout(
		g_dev, e, n, ID3D10Blob_GetBufferPointer(vv->code),
		ID3D10Blob_GetBufferSize(vv->code), &l);
	if (FAILED(hr)) {
		rt_log("[d3d11] input layout for shader %08x: %08lx\n",
		       vi->hash, (unsigned long)hr);
		l = NULL;
	}
	cache_put(&g_layout_c, k, sizeof(*k), h, l);
	return l;
}

static uint64_t g_n_draws, g_n_state, g_n_const, g_t_frame;

/* constants for a stage: through the ring with offsets, or a whole buffer */
static void put_consts(int kind, const void *const *parts,
		       const uint32_t *sizes, int nparts, uint32_t total)
{
	uint8_t buf[4416];
	uint32_t at = 0;

	for (int i = 0; i < nparts; ++i) {
		if (parts[i])
			memcpy(buf + at, parts[i], sizes[i]);
		else
			memset(buf + at, 0, sizes[i]);
		at += sizes[i];
	}
	if (g_b.valid && g_b.cbuf[kind] && g_b.clen[kind] == total &&
	    (!g_cb_offsets || g_b.cwrap[kind] == g_cring.wraps) &&
	    !memcmp(g_b.cache[kind], buf, total))
		return;
	memcpy(g_b.cache[kind], buf, total);
	g_b.clen[kind] = total;
	g_n_const++;
	uint32_t padded = (total + 255) & ~255u;
	ID3D11Buffer *b;
	UINT first = 0, count = padded / 16;

	if (g_cb_offsets) {
		uint32_t off = ring_put(&g_cring, buf, total, 256);

		if (off == ~0u)
			return;
		b = g_cring.buf, first = off / 16;
	} else {
		D3D11_MAPPED_SUBRESOURCE m;

		b = g_cb_plain[kind];
		if (FAILED(ID3D11DeviceContext_Map(g_ctx, (ID3D11Resource *)b,
						   0, D3D11_MAP_WRITE_DISCARD,
						   0, &m)))
			return;
		memcpy(m.pData, buf, total);
		ID3D11DeviceContext_Unmap(g_ctx, (ID3D11Resource *)b, 0);
	}
	g_b.cbuf[kind] = b, g_b.coff[kind] = first;
	g_b.cwrap[kind] = g_cring.wraps;
	if (g_cb_offsets) {
		if (kind != 1)
			ID3D11DeviceContext1_VSSetConstantBuffers1(
				g_ctx1, kind, 1, &b, &first, &count);
		if (kind != 0)
			ID3D11DeviceContext1_PSSetConstantBuffers1(
				g_ctx1, kind, 1, &b, &first, &count);
	} else {
		if (kind != 1)
			ID3D11DeviceContext_VSSetConstantBuffers(g_ctx, kind, 1,
								 &b);
		if (kind != 0)
			ID3D11DeviceContext_PSSetConstantBuffers(g_ctx, kind, 1,
								 &b);
	}
}

/* XIV_D3D_SKIPLOG: draws dropped this frame, by reason, logged per frame */
enum { SK_VS, SK_PS, SK_LAYOUT, SK_DATA, SK_N };
static uint32_t g_skip[SK_N], g_skip_frame;
static int g_skiplog = -1;

static void skip(int why)
{
	g_skip[why]++;
}

static void skip_frame(void)
{
	g_skip_frame++;
	if (g_skiplog < 0) {
		const char *e = getenv("XIV_D3D_SKIPLOG");

		g_skiplog = e ? atoi(e) ? atoi(e) : 1 : 0;
	}
	if (g_skiplog == 2)
		rt_log("[d3d11] frame %u: %u draws, %u clears, %u copies\n",
		       g_skip_frame, g_fdraw, g_fclear, g_fcopy);
	g_fdraw = g_fclear = g_fcopy = 0;
	if (g_tracing > 0) {
		trace(":%u", g_seg_draws);
		/* in pieces: the log formats into a fixed buffer */
		for (size_t at = 0; at < g_tn; at += 700)
			rt_log("[d3d11] frame %u passes %u%.700s\n",
			       g_skip_frame, (unsigned)(at / 700),
			       g_trace + at);
	}
	g_tn = 0, g_seg_draws = 0;
	if (g_skiplog && (g_skip[SK_VS] | g_skip[SK_PS] |
			  g_skip[SK_LAYOUT] | g_skip[SK_DATA]))
		rt_log("[d3d11] frame %u dropped draws: vs %u ps %u layout %u data %u\n",
		       g_skip_frame, g_skip[SK_VS], g_skip[SK_PS],
		       g_skip[SK_LAYOUT], g_skip[SK_DATA]);
	memset(g_skip, 0, sizeof(g_skip));
}

void g9_draw(const G9Draw *d)
{
	PROF(P_DRAW);

	if (!g_dev || !d->vs || !d->ps || !d->count || !d->vp.w || !d->vp.h)
		return;
	const SmInfo *vi = &d->vs->info, *pi = &d->ps->info;
	SmOpts vo, po;
	LayoutKey lk;
	uint32_t streams = 0, need_def = 0;

	memset(&vo, 0, sizeof(vo));
	memset(&po, 0, sizeof(po));
	memset(&lk, 0, sizeof(lk));
	for (uint32_t i = 0; i < vi->nin; ++i) {
		const SmDecl *in = &vi->in[i];
		uint32_t reg = in->reg & 15;
		const G9Elem *e = NULL;

		for (uint32_t j = 0; j < d->nel && !e; ++j)
			if (d->el[j].usage == in->usage &&
			    d->el[j].index == in->index)
				e = &d->el[j];
		/* POSITIONT feeds a shader's position too */
		for (uint32_t j = 0; j < d->nel && !e; ++j)
			if (in->usage == SM_POSITION &&
			    d->el[j].usage == SM_POSITIONT &&
			    d->el[j].index == in->index)
				e = &d->el[j];
		uint8_t is_int = 0;
		DXGI_FORMAT f = e ? dx_vertex_format(e->type, &is_int) :
				    DXGI_FORMAT_UNKNOWN;

		lk.attr[reg].used = 1;
		if (e && e->stream < G9_MAX_STREAMS &&
		    d->stream[e->stream].stride && f) {
			vo.attr_int[reg] = is_int;
			streams |= 1u << e->stream;
			lk.attr[reg].fmt = (uint16_t)f;
			lk.attr[reg].slot = e->stream;
			lk.attr[reg].offset = e->offset;
			if (d->stream[e->stream].freq & 0x80000000u)
				lk.attr[reg].inst = 1;
		} else {
			lk.attr[reg].fmt = DXGI_FORMAT_R32G32B32A32_FLOAT;
			lk.attr[reg].slot = G9_MAX_STREAMS;
			need_def = 1;
		}
	}
	/* what the pixel shader reads that the vertex shader does not write */
	for (uint32_t i = 0; i < pi->nin; ++i) {
		int found = 0;

		for (uint32_t j = 0; j < vi->nout; ++j)
			found |= vi->out[j].usage == pi->in[i].usage &&
				 vi->out[j].index == pi->in[i].index;
		if (!found && vo.nvs_extra < 16)
			vo.vs_extra[vo.nvs_extra++] = pi->in[i];
	}
	/* alpha to coverage stands in for the alpha test when multisampled */
	G9Tex *t0 = g_rt[0] ? g_rt[0] : g_ds;
	int a2c = d->rs.atoc && t0 && t0->samples > 1;

	po.alpha_func = a2c ? 0 : d->rs.alpha_func;
	po.no_depth_out = pi->writes_depth && !g_ds;
	int ro = 0;

	for (uint32_t s = 0; s < G9_PS_SAMPLERS; ++s) {
		const G9Tex *t = d->tex[s];

		if (!t || !pi->sampler[s])
			continue;
		if (t->f.depth && pi->sampler[s] == 2) {
			if (t->f.depth_read)
				po.depth_mask |= (uint16_t)(1u << s);
			else
				po.shadow_mask |= (uint16_t)(1u << s);
			if (t == g_ds)
				ro = 1;
		} else {
			po.tex_one[s] = t->f.one;
		}
	}
	Variant *vv = variant(d->vs, &vo), *pv = variant(d->ps, &po);

	if (!vv || !pv) {
		skip(!vv ? SK_VS : SK_PS);
		return;
	}
	lk.vs = vv->ckey;
	ID3D11InputLayout *layout = input_layout(&lk, vv, vi);

	if (!layout && vi->nin) {
		skip(SK_LAYOUT);
		return;
	}

	/* states */
	BlendKey bk;

	memset(&bk, 0, sizeof(bk));
	if (d->rs.blend) {
		bk.blend = 1, bk.src = d->rs.src, bk.dst = d->rs.dst;
		bk.op = d->rs.op;
		if (d->rs.sep_alpha)
			bk.src_a = d->rs.src_a, bk.dst_a = d->rs.dst_a,
			bk.op_a = d->rs.op_a;
		else
			bk.src_a = d->rs.src, bk.dst_a = d->rs.dst,
			bk.op_a = d->rs.op;
		/* BOTHSRCALPHA and BOTHINVSRCALPHA set the destination too */
		if (d->rs.src == 12)
			bk.dst = 6, bk.dst_a = d->rs.sep_alpha ? bk.dst_a : 6;
		if (d->rs.src == 13)
			bk.dst = 5, bk.dst_a = d->rs.sep_alpha ? bk.dst_a : 5;
	} else {
		bk.src = bk.src_a = 2, bk.dst = bk.dst_a = 1;
		bk.op = bk.op_a = 1;
	}
	for (int i = 0; i < G9_MAX_RT; ++i)
		bk.mask[i] = g_rt[i] ? d->rs.write_mask[i] : 0;
	bk.a2c = (uint8_t)a2c;
	DepthKey dk;

	memset(&dk, 0, sizeof(dk));
	dk.z = g_ds && d->rs.zenable;
	dk.zw = dk.z && d->rs.zwrite && !ro;
	dk.zf = dk.z ? d->rs.zfunc : 8;
	dk.st = g_ds && g_ds->f.stencil && d->rs.stencil;
	if (dk.st) {
		dk.two = d->rs.two_sided;
		dk.sread = d->rs.sread, dk.swrite = ro ? 0 : d->rs.swrite;
		dk.f[0] = d->rs.sfail, dk.f[1] = d->rs.szfail;
		dk.f[2] = d->rs.spass, dk.f[3] = d->rs.sfunc;
		if (dk.two)
			dk.cf[0] = d->rs.ccw_sfail, dk.cf[1] = d->rs.ccw_szfail,
			dk.cf[2] = d->rs.ccw_spass, dk.cf[3] = d->rs.ccw_sfunc;
	}
	RastKey rk;

	memset(&rk, 0, sizeof(rk));
	rk.cull = d->rs.cull;
	rk.fill = d->rs.fill == 2;
	if (g_ds && (d->rs.depth_bias != 0 || d->rs.slope_bias != 0)) {
		rk.bias = (int32_t)lrintf(d->rs.depth_bias *
					  dx_bias_scale(g_ds->f.rtv));
		rk.slope = d->rs.slope_bias;
	}
	ID3D11BlendState *bs = blend_state(&bk);
	ID3D11DepthStencilState *ds = depth_state(&dk);
	ID3D11RasterizerState *rs = rast_state(&rk);

	/* targets */
	bind_targets(d->rs.srgb_write, ro);
	uint32_t tw, th;

	target_size(&tw, &th);

	/* constants */
	SmAux aux;
	float vw = (float)d->vp.w, vh = (float)d->vp.h;

	memset(&aux, 0, sizeof(aux));
	aux.half_pixel[0] = 1.0f / vw;
	aux.half_pixel[1] = -1.0f / vh;
	aux.alpha_ref[0] = (d->rs.alpha_ref & 255) / 255.0f;
	for (uint32_t s = 0; s < G9_PS_SAMPLERS; ++s)
		aux.lod_bias[s] = d->samp[s].lod_bias;
	memcpy(aux.clip, d->clip, sizeof(aux.clip));
	aux.clip_on[0] = d->clip_on;
	aux.rscale[0] = aux.rscale[1] = 1.0f;
	const void *vparts[3] = { d->vsc, d->vsi, d->vsb };
	const uint32_t vsizes[3] = { G9_VS_FLOATS * 16, 16 * 16, 16 * 4 };
	const void *pparts[3] = { d->psc, d->psi, d->psb };
	const uint32_t psizes[3] = { G9_PS_FLOATS * 16, 16 * 16, 16 * 4 };
	const void *aparts[1] = { &aux };
	const uint32_t asizes[1] = { sizeof(aux) };

	if (g_cb_offsets)
		ring_reserve(&g_cring, 3 * 4608);
	put_consts(0, vparts, vsizes, 3, 4416);
	put_consts(1, pparts, psizes, 3, 3904);
	put_consts(2, aparts, asizes, 1, sizeof(aux));

	/* vertices */
	ID3D11Buffer *vb[G9_MAX_STREAMS + 1];
	UINT voff[G9_MAX_STREAMS + 1], vstride[G9_MAX_STREAMS + 1];
	uint32_t n;
	int topo = dx_topology(d->prim, d->count, &n);
	uint32_t need = n * 4 + 16;

	for (uint32_t s = 0; s < G9_MAX_STREAMS; ++s)
		if ((streams & (1u << s)) && !d->stream[s].buf)
			need += d->stream[s].size + 16;
	ring_reserve(&g_vring, need);

	for (uint32_t s = 0; s < G9_MAX_STREAMS; ++s) {
		vb[s] = NULL, voff[s] = 0, vstride[s] = 0;
		if (!(streams & (1u << s)))
			continue;
		const G9Stream *st = &d->stream[s];

		vstride[s] = st->stride;
		if (st->buf) {
			vb[s] = st->buf->buf, voff[s] = st->offset;
		} else if (st->data) {
			uint32_t off = ring_put(&g_vring, st->data, st->size,
						16);
			if (off == ~0u)
				return;
			vb[s] = g_vring.buf, voff[s] = off;
		} else {
			return;
		}
	}
	vb[G9_MAX_STREAMS] = need_def ? g_default_attr : NULL;
	voff[G9_MAX_STREAMS] = 0, vstride[G9_MAX_STREAMS] = 0;

	/* indices */
	ID3D11Buffer *ib = NULL;
	UINT ioff = 0, first = d->first;
	DXGI_FORMAT ifmt = DXGI_FORMAT_R32_UINT;

	if (d->index_size) {
		uint32_t isz = d->index_size;

		if (d->prim == 6 || !d->ibuf || (d->ibuf_offset % isz)) {
			/* Fans become lists. Indices go through the ring. */
			const uint8_t *src = d->idata;
			uint32_t *out = malloc((size_t)n * 4);

			if (!src || !out) {
				free(out);
				return;
			}
			for (uint32_t i = 0; i < n; ++i) {
				uint32_t at = i;

				if (d->prim == 6)
					at = i % 3 == 0 ? 0 : i / 3 + i % 3;
				at += d->first;
				if (isz == 2)
					out[i] = ((const uint16_t *)src)[at];
				else
					out[i] = ((const uint32_t *)src)[at];
			}
			ioff = ring_put(&g_vring, out, n * 4, 16);
			free(out);
			if (ioff == ~0u)
				return;
			ib = g_vring.buf, first = 0;
		} else {
			ib = d->ibuf->buf, ioff = d->ibuf_offset;
			ifmt = isz == 2 ? DXGI_FORMAT_R16_UINT :
					  DXGI_FORMAT_R32_UINT;
		}
	} else if (d->prim == 6) {
		uint32_t *out = malloc((size_t)n * 4);

		if (!out)
			return;
		for (uint32_t i = 0; i < n; ++i)
			out[i] = d->first + (i % 3 == 0 ? 0 : i / 3 + i % 3);
		ioff = ring_put(&g_vring, out, n * 4, 16);
		free(out);
		if (ioff == ~0u)
			return;
		ib = g_vring.buf, first = 0;
	}

	/* textures and samplers */
	for (uint32_t b = 0; b < G9_SAMPLERS; ++b) {
		int vs = b >= G9_PS_SAMPLERS;
		uint32_t s = vs ? b - G9_PS_SAMPLERS : b;
		uint8_t type = vs ? (s < 16 ? vi->sampler[s] : 0) :
				    pi->sampler[s];

		if (!type || (vs && s >= G9_VS_SAMPLERS))
			continue;
		G9Tex *t = d->tex[b];
		int want = type == 3 ? G9_TEX_CUBE :
			   type == 4 ? G9_TEX_3D :
				       G9_TEX_2D;
		int cmp = !vs && ((po.shadow_mask >> s) & 1);
		int dep = !vs && ((po.depth_mask >> s) & 1);
		ID3D11ShaderResourceView *v = NULL;

		if (t && t->type == want && (!t->f.depth || cmp || dep)) {
			v = d->samp[b].srgb && t->srv_srgb ? t->srv_srgb :
							     t->srv;
			/* a bound target cannot be sampled */
			for (int i = 0; i < G9_MAX_RT; ++i)
				if (g_rt[i] == t)
					v = NULL;
			if (t == g_ds && !ro)
				v = NULL;
		}
		if (!v)
			v = g_dummy_srv[want == G9_TEX_CUBE ? 1 :
					want == G9_TEX_3D   ? 2 :
							      0];
		ID3D11SamplerState *sp = sampler_state(&d->samp[b], cmp);

		if (v != g_b.srv[b]) {
			if (vs)
				ID3D11DeviceContext_VSSetShaderResources(
					g_ctx, s, 1, &v);
			else
				ID3D11DeviceContext_PSSetShaderResources(
					g_ctx, s, 1, &v);
			g_b.srv[b] = v;
		}
		if (sp != g_b.samp[b]) {
			if (vs)
				ID3D11DeviceContext_VSSetSamplers(g_ctx, s, 1,
								  &sp);
			else
				ID3D11DeviceContext_PSSetSamplers(g_ctx, s, 1,
								  &sp);
			g_b.samp[b] = sp;
		}
	}

	/* the rest of the pipeline, where it changed */
	if (bs != g_b.blend || d->rs.blend_factor != g_b.bf) {
		uint32_t c = d->rs.blend_factor;
		float f[4] = { ((c >> 16) & 255) / 255.0f,
			       ((c >> 8) & 255) / 255.0f, (c & 255) / 255.0f,
			       (c >> 24) / 255.0f };

		ID3D11DeviceContext_OMSetBlendState(g_ctx, bs, f, 0xFFFFFFFF);
		g_b.blend = bs, g_b.bf = c, g_n_state++;
	}
	if (ds != g_b.depth || (d->rs.stencil_ref & 255) != g_b.sref) {
		ID3D11DeviceContext_OMSetDepthStencilState(
			g_ctx, ds, d->rs.stencil_ref & 255);
		g_b.depth = ds, g_b.sref = d->rs.stencil_ref & 255;
		g_n_state++;
	}
	if (rs != g_b.rast) {
		ID3D11DeviceContext_RSSetState(g_ctx, rs);
		g_b.rast = rs, g_n_state++;
	}
	if (layout != g_b.layout) {
		ID3D11DeviceContext_IASetInputLayout(g_ctx, layout);
		g_b.layout = layout;
	}
	if ((ID3D11VertexShader *)vv->sh != g_b.vs) {
		ID3D11DeviceContext_VSSetShader(g_ctx, vv->sh, NULL, 0);
		g_b.vs = vv->sh;
	}
	if ((ID3D11PixelShader *)pv->sh != g_b.ps) {
		ID3D11DeviceContext_PSSetShader(g_ctx, pv->sh, NULL, 0);
		g_b.ps = pv->sh;
	}
	if ((uint32_t)topo != g_b.topo) {
		ID3D11DeviceContext_IASetPrimitiveTopology(g_ctx, topo);
		g_b.topo = topo;
	}
	for (uint32_t s = 0; s <= G9_MAX_STREAMS; ++s)
		if (vb[s] && (vb[s] != g_b.vb[s] || voff[s] != g_b.voff[s] ||
			      vstride[s] != g_b.vstride[s])) {
			ID3D11DeviceContext_IASetVertexBuffers(
				g_ctx, s, 1, &vb[s], &vstride[s], &voff[s]);
			g_b.vb[s] = vb[s], g_b.voff[s] = voff[s];
			g_b.vstride[s] = vstride[s];
		}
	if (ib && (ib != g_b.ib || ioff != g_b.ioff || ifmt != g_b.ifmt)) {
		ID3D11DeviceContext_IASetIndexBuffer(g_ctx, ib, ifmt, ioff);
		g_b.ib = ib, g_b.ioff = ioff, g_b.ifmt = ifmt;
	}
	D3D11_VIEWPORT vp = { (float)d->vp.x, (float)d->vp.y, vw, vh,
			      d->vp.minz, d->vp.maxz };

	set_viewport(&vp);
	D3D11_RECT sc = { 0, 0, (LONG)tw, (LONG)th };

	if (d->rs.scissor) {
		sc.left = d->scissor[0] > 0 ? d->scissor[0] : 0;
		sc.top = d->scissor[1] > 0 ? d->scissor[1] : 0;
		sc.right = d->scissor[2] < (int32_t)tw ? d->scissor[2] :
							 (int32_t)tw;
		sc.bottom = d->scissor[3] < (int32_t)th ? d->scissor[3] :
							  (int32_t)th;
		if (sc.right <= sc.left || sc.bottom <= sc.top)
			return;
	}
	set_scissor(&sc);
	g_b.valid = 1;
	uint32_t inst = d->instances ? d->instances : 1;

	if (ib) {
		int32_t base = d->index_size ? d->base_vertex : 0;

		if (inst > 1)
			ID3D11DeviceContext_DrawIndexedInstanced(
				g_ctx, n, inst, first, base, 0);
		else
			ID3D11DeviceContext_DrawIndexed(g_ctx, n, first, base);
	} else if (inst > 1) {
		ID3D11DeviceContext_DrawInstanced(g_ctx, n, inst, d->first, 0);
	} else {
		ID3D11DeviceContext_Draw(g_ctx, n, d->first);
	}
	g_n_draws++, g_fdraw++, g_seg_draws++;
}

/* --- present ------------------------------------------------------------ */
static ID3D11RenderTargetView *g_swap_rtv;

static void swap_views(void)
{
	ID3D11Texture2D *bb = NULL;

	if (g_swap_rtv)
		ID3D11RenderTargetView_Release(g_swap_rtv), g_swap_rtv = NULL;
	if (FAILED(IDXGISwapChain1_GetBuffer(g_swap, 0, &IID_ID3D11Texture2D,
					     (void **)&bb)))
		return;
	ID3D11Device_CreateRenderTargetView(g_dev, (ID3D11Resource *)bb, NULL,
					    &g_swap_rtv);
	ID3D11Texture2D_Release(bb);
}

static void swap_resize(uint32_t w, uint32_t h)
{
	if (!g_swap || (w == g_swap_w && h == g_swap_h) || !w || !h)
		return;
	ID3D11DeviceContext_OMSetRenderTargets(g_ctx, 0, NULL, NULL);
	g_targets_dirty = 1;
	if (g_swap_rtv)
		ID3D11RenderTargetView_Release(g_swap_rtv), g_swap_rtv = NULL;
	ID3D11DeviceContext_Flush(g_ctx);
	HRESULT hr = IDXGISwapChain1_ResizeBuffers(
		g_swap, 0, w, h, DXGI_FORMAT_UNKNOWN,
		g_tearing ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0);
	if (FAILED(hr))
		rt_log("[d3d11] resize to %ux%u: %08lx\n", w, h,
		       (unsigned long)hr);
	g_swap_w = w, g_swap_h = h;
	swap_views();
}

/*
 * GPU time per frame from timestamp queries. Results are read four frames
 * later and never waited for.
 */
#define GQ 4
static ID3D11Query *g_gq_dis[GQ], *g_gq_t0[GQ], *g_gq_t1[GQ];
static uint32_t g_gq_frame;
static uint64_t g_gpu_ns, g_gpu_n;

/* Whether query q has its answer, n bytes at out. */
static int query_done(ID3D11Query *q, void *out, UINT n)
{
	return ID3D11DeviceContext_GetData(
		       g_ctx, (ID3D11Asynchronous *)q, out, n,
		       D3D11_ASYNC_GETDATA_DONOTFLUSH) == S_OK;
}

static void gpu_frame_begin(void)
{
	uint32_t i = g_gq_frame % GQ;

	if (!g_gq_dis[i]) {
		D3D11_QUERY_DESC d = { D3D11_QUERY_TIMESTAMP_DISJOINT, 0 };
		D3D11_QUERY_DESC t = { D3D11_QUERY_TIMESTAMP, 0 };

		if (FAILED(ID3D11Device_CreateQuery(g_dev, &d, &g_gq_dis[i])) ||
		    FAILED(ID3D11Device_CreateQuery(g_dev, &t, &g_gq_t0[i])) ||
		    FAILED(ID3D11Device_CreateQuery(g_dev, &t, &g_gq_t1[i])))
			return;
	} else if (g_gq_frame >= GQ) {
		D3D11_QUERY_DATA_TIMESTAMP_DISJOINT dj;
		UINT64 a, b;

		if (query_done(g_gq_dis[i], &dj, sizeof(dj)) &&
		    query_done(g_gq_t0[i], &a, sizeof(a)) &&
		    query_done(g_gq_t1[i], &b, sizeof(b)) &&
		    !dj.Disjoint && dj.Frequency && b > a) {
			g_gpu_ns += (b - a) * 1000000000ull / dj.Frequency;
			g_gpu_n++;
		}
	}
	ID3D11DeviceContext_Begin(g_ctx, (ID3D11Asynchronous *)g_gq_dis[i]);
	ID3D11DeviceContext_End(g_ctx, (ID3D11Asynchronous *)g_gq_t0[i]);
}

static void gpu_frame_end(void)
{
	uint32_t i = g_gq_frame % GQ;

	if (!g_gq_dis[i])
		return;
	ID3D11DeviceContext_End(g_ctx, (ID3D11Asynchronous *)g_gq_t1[i]);
	ID3D11DeviceContext_End(g_ctx, (ID3D11Asynchronous *)g_gq_dis[i]);
	g_gq_frame++;
}

static int cmp_u32(const void *a, const void *b)
{
	uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;

	return x < y ? -1 : x > y;
}

/* Every 600 frames: frame time percentiles and where the time went. */
static void prof_frame(uint64_t present_ns)
{
	static uint32_t frames, ft[600];
	static uint64_t last, prev, present;
	uint64_t now = rt_monotonic_ns();
	char line[512];
	int at = 0;

	present += present_ns;
	if (prev)
		ft[frames % 600] = (uint32_t)((now - prev) / 1000);
	prev = now;
	if (++frames % 600)
		return;
	qsort(ft, 600, sizeof(ft[0]), cmp_u32);
	rt_log("[d3d11] %.1f fps; frame ms p50 %.1f p95 %.1f p99 %.1f max %.1f; per frame: %.0f draws, %.0f state changes, %.0f constant uploads, present wait %.2f ms; shaders compiled %u, from disk %u\n",
	       last ? 600e9 / (double)(now - last) : 0.0, ft[300] / 1e3,
	       ft[570] / 1e3, ft[594] / 1e3, ft[599] / 1e3, g_n_draws / 600.0,
	       g_n_state / 600.0, g_n_const / 600.0, present / 6e8,
	       g_compiles, g_cache_hits);
	for (int k = 0; k < P_N; ++k)
		if (g_pn[k])
			at += snprintf(line + at, sizeof(line) - at,
				       " %s %.2f ms (%.0f)", g_pname[k],
				       g_pt[k] / 6e8, g_pn[k] / 600.0);
	rt_log("[d3d11] ms per frame (calls):%s; gpu %.2f ms\n", line,
	       g_gpu_n ? g_gpu_ns / 1e6 / g_gpu_n : 0.0);
	g_gpu_ns = g_gpu_n = 0;
	memset(g_pt, 0, sizeof(g_pt));
	memset(g_pn, 0, sizeof(g_pn));
	last = now, present = 0;
	g_n_draws = g_n_state = g_n_const = 0;
}

/* The FPS counter (gfx9_fps.h), at the top left of the picture at (x, y). */
static void draw_fps(float x, float y, float h)
{
	static G9Tex *tex;
	static uint32_t pix[FPS_W * FPS_H];
	int w = 0;

	if (!tex)
		tex = g9_tex_create(G9_TEX_2D, F_A8R8G8B8, FPS_W, FPS_H, 1, 1,
				    G9_USE_SAMPLE);
	if (!tex)
		return;
	if (fps_frame(pix, &w))
		g9_tex_upload(tex, 0, 0, 0, 0, 0, FPS_W, FPS_H, 1, pix,
			      FPS_W * 4, FPS_W * FPS_H * 4);
	float px = fmaxf(2.0f, roundf(h / 360.0f));
	float rect[4] = { x + 4 * px, y + 4 * px, x + (4 + w) * px,
			  y + (4 + FPS_H) * px };
	float uv[4] = { 0, 0, (float)w / FPS_W, 1 };
	BlendKey bk;

	memset(&bk, 0, sizeof(bk));
	bk.blend = 1, bk.mask[0] = 15;
	bk.src = 5, bk.dst = 6, bk.op = 1; /* source alpha over */
	bk.src_a = 2, bk.dst_a = 1, bk.op_a = 1;
	float bf[4] = { 0 };

	ID3D11DeviceContext_OMSetBlendState(g_ctx, blend_state(&bk), bf,
					    0xFFFFFFFF);
	util_quad(g_util_blit, g_swap_w, g_swap_h, rect, uv, NULL, 0,
		  tex->srv, g_point);
}

void g9_present(G9Tex *bb)
{
	PROF(P_PRESENT);

	skip_frame();
	if (!g_dev || !g_swap)
		return;
	int w = 0, h = 0;

	SDL_GetWindowSizeInPixels(g_win, &w, &h);
	if (w > 0 && h > 0)
		swap_resize((uint32_t)w, (uint32_t)h);
	if (!g_swap_rtv)
		swap_views();
	if (bb && bb->samples > 1)
		bb = resolve(bb);
	if (g_swap_rtv && bb && bb->srv) {
		float black[4] = { 0, 0, 0, 1 };

		ID3D11DeviceContext_OMSetRenderTargets(g_ctx, 1, &g_swap_rtv,
						       NULL);
		g_targets_dirty = 1;
		unbind_srvs();
		/* The back buffer scaled to the window, aspect kept. */
		float s = fminf((float)g_swap_w / bb->w,
				(float)g_swap_h / bb->h);
		float qw = bb->w * s, qh = bb->h * s;
		float x0 = floorf((g_swap_w - qw) / 2),
		      y0 = floorf((g_swap_h - qh) / 2);
		float rect[4] = { x0, y0, x0 + qw, y0 + qh };

		if (qw != (float)g_swap_w || qh != (float)g_swap_h)
			ID3D11DeviceContext_ClearRenderTargetView(
				g_ctx, g_swap_rtv, black);
		BlendKey bk;

		memset(&bk, 0, sizeof(bk));
		bk.mask[0] = 15, bk.src = bk.src_a = 2, bk.dst = bk.dst_a = 1;
		bk.op = bk.op_a = 1;
		DepthKey dk;

		memset(&dk, 0, sizeof(dk));
		dk.zf = 8;
		RastKey rk;

		memset(&rk, 0, sizeof(rk));
		rk.cull = 1;
		float bf[4] = { 0 };

		ID3D11DeviceContext_OMSetBlendState(g_ctx, blend_state(&bk), bf,
						    0xFFFFFFFF);
		ID3D11DeviceContext_OMSetDepthStencilState(
			g_ctx, depth_state(&dk), 0);
		ID3D11DeviceContext_RSSetState(g_ctx, rast_state(&rk));
		int exact = qw == (float)bb->w && qh == (float)bb->h;

		util_quad(g_util_opaque, g_swap_w, g_swap_h, rect, NULL, NULL,
			  0, bb->srv, exact ? g_point : g_linear);
		if (fps_enabled())
			draw_fps(x0, y0, qh);
		ID3D11ShaderResourceView *none = NULL;

		ID3D11DeviceContext_PSSetShaderResources(g_ctx, 0, 1, &none);
	}
	UINT flags = !g_vsync && g_tearing ? DXGI_PRESENT_ALLOW_TEARING : 0;

	if (g_prof)
		gpu_frame_end();
	uint64_t t0 = rt_monotonic_ns();
	HRESULT hr = IDXGISwapChain1_Present(g_swap, g_vsync ? 1 : 0, flags);

	if (g_prof)
		gpu_frame_begin();

	if (hr == DXGI_ERROR_DEVICE_REMOVED || hr == DXGI_ERROR_DEVICE_RESET) {
		static int told;

		if (!told++) {
			HRESULT r = ID3D11Device_GetDeviceRemovedReason(g_dev);

			rt_log("[d3d11] device removed: %08lx\n",
			       (unsigned long)r);
		}
	}
	if (g_debug)
		log_debug_messages();
	if (g_prof) {
		static DxPace pace = { .log = 1 };

		dx_pace_frame(&pace, (IDXGISwapChain *)g_swap);
		prof_frame(rt_monotonic_ns() - t0);
	}
}

void g9_overlay(G9Tex *backbuffer)
{
	(void)backbuffer;
}

void g9_hud(G9Tex *backbuffer, const uint8_t *rgba, int w, int h, int changed,
	    void (*place)(int sw, int sh, int w, int h, int *x, int *y,
			  int *scale))
{
	(void)backbuffer, (void)rgba, (void)w, (void)h, (void)changed,
		(void)place;
}

void g9_resize(uint32_t w, uint32_t h)
{
	(void)w, (void)h; /* the swap chain follows the window */
}

void g9_finish(void)
{
	PROF(P_FINISH);

	if (!g_dev)
		return;
	D3D11_QUERY_DESC qd = { D3D11_QUERY_EVENT, 0 };
	ID3D11Query *q = NULL;

	if (FAILED(ID3D11Device_CreateQuery(g_dev, &qd, &q)))
		return;
	ID3D11DeviceContext_End(g_ctx, (ID3D11Asynchronous *)q);
	BOOL done = FALSE;

	while (ID3D11DeviceContext_GetData(g_ctx, (ID3D11Asynchronous *)q,
					   &done, sizeof(done), 0) == S_FALSE)
		SwitchToThread();
	ID3D11Query_Release(q);
}

uint64_t g9_pace_refresh_ns(void)
{
	return 0;
}

int navdraw_key(int sc, int down, int shift)
{
	(void)sc, (void)down, (void)shift;
	return 0;
}

/* --- init --------------------------------------------------------------- */
static void cache_dir_init(void)
{
	const char *e = getenv("XIV_D3D_CACHE");

	if (e) {
		snprintf(g_cache_dir, sizeof(g_cache_dir), "%s", e);
	} else {
		const char *base = getenv("LOCALAPPDATA");

		if (!base)
			return;
		snprintf(g_cache_dir, sizeof(g_cache_dir),
			 "%s\\xiv-on-anything", base);
		CreateDirectoryA(g_cache_dir, NULL);
		strncat(g_cache_dir, "\\shaders-d3d11",
			sizeof(g_cache_dir) - strlen(g_cache_dir) - 1);
	}
	if (g_cache_dir[0])
		CreateDirectoryA(g_cache_dir, NULL);
}

static int has_format(DXGI_FORMAT f, UINT need)
{
	UINT sup = 0;

	return SUCCEEDED(ID3D11Device_CheckFormatSupport(g_dev, f, &sup)) &&
	       (sup & need) == need;
}

int g9_init(void *sdl_window, int vsync)
{
	g_win = sdl_window;
	const char *vs = getenv("XIV_VSYNC");

	g_vsync = vs ? atoi(vs) != 0 : vsync;
	g_debug = getenv("XIV_D3D_DEBUG") && atoi(getenv("XIV_D3D_DEBUG"));
	g_prof = getenv("XIV_D3D_PROF") && atoi(getenv("XIV_D3D_PROF"));
	g_dump_dir = getenv("XIV_D3D_DUMP");
	g_sync_compile = getenv("XIV_D3D_SYNC") &&
			 atoi(getenv("XIV_D3D_SYNC"));
	g_hwnd = (HWND)SDL_GetPointerProperty(
		SDL_GetWindowProperties(g_win),
		SDL_PROP_WINDOW_WIN32_HWND_POINTER, NULL);
	if (!g_hwnd) {
		rt_log("[d3d11] no window handle\n");
		return 0;
	}
	D3D_FEATURE_LEVEL want[] = { D3D_FEATURE_LEVEL_11_1,
				     D3D_FEATURE_LEVEL_11_0 }, got;
	UINT flags = D3D11_CREATE_DEVICE_BGRA_SUPPORT |
		     (g_debug ? D3D11_CREATE_DEVICE_DEBUG : 0);
	HRESULT hr = D3D11CreateDevice(NULL, D3D_DRIVER_TYPE_HARDWARE, NULL,
				       flags, want, 2, D3D11_SDK_VERSION,
				       &g_dev, &got, &g_ctx);
	if (FAILED(hr) && g_debug) {
		rt_log("[d3d11] no debug layer: %08lx\n", (unsigned long)hr);
		g_debug = 0;
		flags &= ~D3D11_CREATE_DEVICE_DEBUG;
		hr = D3D11CreateDevice(NULL, D3D_DRIVER_TYPE_HARDWARE, NULL,
				       flags, want, 2, D3D11_SDK_VERSION,
				       &g_dev, &got, &g_ctx);
	}
	if (FAILED(hr)) {
		rt_log("[d3d11] no device: %08lx\n", (unsigned long)hr);
		return 0;
	}
	if (g_debug)
		ID3D11Device_QueryInterface(g_dev, &IID_ID3D11InfoQueue,
					    (void **)&g_info);
	ID3D11Device_QueryInterface(g_dev, &IID_ID3D11Device1,
				    (void **)&g_dev1);
	ID3D11DeviceContext_QueryInterface(g_ctx, &IID_ID3D11DeviceContext1,
					   (void **)&g_ctx1);
	D3D11_FEATURE_DATA_D3D11_OPTIONS opt;

	memset(&opt, 0, sizeof(opt));
	if (g_dev1)
		ID3D11Device_CheckFeatureSupport(
			g_dev, D3D11_FEATURE_D3D11_OPTIONS, &opt,
			sizeof(opt));
	g_cb_offsets = g_ctx1 && opt.ConstantBufferOffsetting &&
		       opt.MapNoOverwriteOnDynamicConstantBuffer;
	UINT rt = D3D11_FORMAT_SUPPORT_TEXTURE2D |
		  D3D11_FORMAT_SUPPORT_SHADER_SAMPLE |
		  D3D11_FORMAT_SUPPORT_RENDER_TARGET;
	dx_has_565 = has_format(DXGI_FORMAT_B5G6R5_UNORM, rt);
	dx_has_5551 = has_format(DXGI_FORMAT_B5G5R5A1_UNORM, rt);
	dx_has_4444 = has_format(DXGI_FORMAT_B4G4R4A4_UNORM, rt);
	dx_has_bgrx_rt = has_format(DXGI_FORMAT_B8G8R8X8_UNORM, rt);

	IDXGIDevice *xd = NULL;
	IDXGIAdapter *ad = NULL;
	IDXGIFactory2 *fac = NULL;

	ID3D11Device_QueryInterface(g_dev, &IID_IDXGIDevice, (void **)&xd);
	IDXGIDevice_GetAdapter(xd, &ad);
	IDXGIAdapter_GetParent(ad, &IID_IDXGIFactory2, (void **)&fac);
	DXGI_ADAPTER_DESC adesc;

	IDXGIAdapter_GetDesc(ad, &adesc);
	{
		IDXGIFactory5 *f5 = NULL;
		BOOL tear = FALSE;

		if (SUCCEEDED(IDXGIFactory2_QueryInterface(
			    fac, &IID_IDXGIFactory5, (void **)&f5))) {
			IDXGIFactory5_CheckFeatureSupport(
				f5, DXGI_FEATURE_PRESENT_ALLOW_TEARING, &tear,
				sizeof(tear));
			IDXGIFactory5_Release(f5);
		}
		g_tearing = tear;
	}
	int w = 0, h = 0;

	SDL_GetWindowSizeInPixels(g_win, &w, &h);
	g_swap_w = w > 0 ? (uint32_t)w : 1, g_swap_h = h > 0 ? (uint32_t)h : 1;
	DXGI_SWAP_CHAIN_DESC1 sd;

	memset(&sd, 0, sizeof(sd));
	sd.Width = g_swap_w, sd.Height = g_swap_h;
	sd.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
	sd.SampleDesc.Count = 1;
	sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
	sd.BufferCount = 3;
	sd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
	sd.AlphaMode = DXGI_ALPHA_MODE_IGNORE;
	sd.Flags = g_tearing ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0;
	hr = IDXGIFactory2_CreateSwapChainForHwnd(fac, (IUnknown *)g_dev,
						  g_hwnd, &sd, NULL, NULL,
						  &g_swap);
	if (FAILED(hr)) {
		rt_log("[d3d11] no swap chain: %08lx\n", (unsigned long)hr);
		return 0;
	}
	IDXGIFactory2_MakeWindowAssociation(fac, g_hwnd,
					    DXGI_MWA_NO_ALT_ENTER);
	IDXGIDevice1 *xd1 = NULL;

	if (SUCCEEDED(IDXGIDevice_QueryInterface(xd, &IID_IDXGIDevice1,
						 (void **)&xd1))) {
		IDXGIDevice1_SetMaximumFrameLatency(xd1, 2);
		IDXGIDevice1_Release(xd1);
	}
	IDXGIFactory2_Release(fac);
	IDXGIAdapter_Release(ad);
	IDXGIDevice_Release(xd);
	swap_views();
	if (!ring_new(&g_vring, VRING_SIZE,
		      D3D11_BIND_VERTEX_BUFFER | D3D11_BIND_INDEX_BUFFER))
		return 0;
	if (g_cb_offsets) {
		if (!ring_new(&g_cring, CRING_SIZE,
			      D3D11_BIND_CONSTANT_BUFFER))
			g_cb_offsets = 0;
	}
	for (int i = 0; i < 3; ++i) {
		D3D11_BUFFER_DESC d = { 4608,	 D3D11_USAGE_DYNAMIC,
					D3D11_BIND_CONSTANT_BUFFER,
					D3D11_CPU_ACCESS_WRITE,
					0,	 0 };
		ID3D11Device_CreateBuffer(g_dev, &d, NULL, &g_cb_plain[i]);
	}
	if (!util_init())
		return 0;
	cache_dir_init();
	char name[128];

	WideCharToMultiByte(CP_UTF8, 0, adesc.Description, -1, name,
			    sizeof(name), NULL, NULL);
	rt_log("[d3d11] %s, feature level %x.%x, %ux%u, vsync %d, tearing %d, constant offsets %d, 16-bit formats %d%d%d, shader cache %s\n",
	       name, got >> 12, (got >> 8) & 15, g_swap_w, g_swap_h, g_vsync,
	       g_tearing, g_cb_offsets, dx_has_565, dx_has_5551, dx_has_4444,
	       g_cache_dir[0] ? g_cache_dir : "off");
	return 1;
}
