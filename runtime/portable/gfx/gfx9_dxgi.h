/*
 * D3D9 formats and states as DXGI and Direct3D 10+ take them, shared by the
 * D3D11 and D3D12 back ends.
 *
 * D3D11 and D3D12 are D3D9's descendants: compare functions, stencil
 * operations, blend factors and operations, address modes and write masks
 * keep D3D9's numbers, and depth formats are the same bits. So the picture
 * can match D3D9's exactly where the Vulkan and Metal back ends approximate:
 * 24-bit fixed-point depth, 16-bit colour targets, X8 targets whose alpha
 * reads as 1, and sRGB writes.
 */
#pragma once

#include <dxgi.h>
#include <stdint.h>
#include <string.h>

#include "gfx9_texconv.h"

/* Upload conversions for formats DXGI has no equal for. */
enum {
	DXC_NONE,
	DXC_L8, /* L8 to RGBA8 (l, l, l, 1) */
	DXC_A8L8, /* A8L8 to RGBA8 (l, l, l, a) */
	DXC_A4L4, /* A4L4 to RGBA8 */
	DXC_L16, /* L16 to RGBA16 (l, l, l, 1) */
	DXC_565, /* 16-bit formats to BGRA8, where the GPU lacks them */
	DXC_X555,
	DXC_1555,
	DXC_4444,
	DXC_X444,
	DXC_ARGB10, /* A2R10G10B10 to A2B10G10R10 */
};

typedef struct DxFmt {
	DXGI_FORMAT res; /* the resource, typeless when views differ */
	DXGI_FORMAT srv; /* sampled */
	DXGI_FORMAT srgb; /* sampled through sRGB, or UNKNOWN */
	DXGI_FORMAT rtv; /* render target or depth-stencil view */
	DXGI_FORMAT rtv_srgb; /* render target with sRGB writes, or UNKNOWN */
	uint8_t conv; /* DXC_* */
	uint8_t texel; /* bytes per texel as D3D9 lays them out */
	uint8_t vtexel; /* ... and as the resource holds them */
	uint8_t block; /* bytes per 4x4 block for BC formats, else 0 */
	uint8_t depth, stencil, depth_read;
	uint8_t one; /* channels D3D9 reads as 1 that this one lacks (SmOpts) */
} DxFmt;

/* The GPU's optional 16-bit colour formats (filled at device creation). */
extern int dx_has_565, dx_has_5551, dx_has_4444, dx_has_bgrx_rt;

static inline DxFmt dx_fmt(uint32_t f)
{
	DxFmt r;

	memset(&r, 0, sizeof(r));
	r.res = DXGI_FORMAT_B8G8R8A8_TYPELESS;
	r.srv = r.rtv = DXGI_FORMAT_B8G8R8A8_UNORM;
	r.srgb = r.rtv_srgb = DXGI_FORMAT_B8G8R8A8_UNORM_SRGB;
	r.texel = r.vtexel = 4;
	switch (f) {
	case F_A8R8G8B8:
		break;
	case F_X8R8G8B8:
		if (dx_has_bgrx_rt) {
			r.res = DXGI_FORMAT_B8G8R8X8_TYPELESS;
			r.srv = r.rtv = DXGI_FORMAT_B8G8R8X8_UNORM;
			r.srgb = r.rtv_srgb = DXGI_FORMAT_B8G8R8X8_UNORM_SRGB;
		} else {
			r.one = 8;
		}
		break;
	case F_A8B8G8R8:
	case F_X8B8G8R8:
		r.res = DXGI_FORMAT_R8G8B8A8_TYPELESS;
		r.srv = r.rtv = DXGI_FORMAT_R8G8B8A8_UNORM;
		r.srgb = r.rtv_srgb = DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
		r.one = f == F_X8B8G8R8 ? 8 : 0;
		break;
	case F_R5G6B5:
		if (dx_has_565) {
			r.res = r.srv = r.rtv = DXGI_FORMAT_B5G6R5_UNORM;
			r.srgb = r.rtv_srgb = DXGI_FORMAT_UNKNOWN;
			r.texel = r.vtexel = 2;
		} else {
			r.conv = DXC_565, r.texel = 2;
		}
		break;
	case F_X1R5G5B5:
	case F_A1R5G5B5:
		if (dx_has_5551) {
			r.res = r.srv = r.rtv = DXGI_FORMAT_B5G5R5A1_UNORM;
			r.srgb = r.rtv_srgb = DXGI_FORMAT_UNKNOWN;
			r.texel = r.vtexel = 2;
			r.one = f == F_X1R5G5B5 ? 8 : 0;
		} else {
			r.conv = f == F_X1R5G5B5 ? DXC_X555 : DXC_1555;
			r.texel = 2;
		}
		break;
	case F_A4R4G4B4:
	case F_X4R4G4B4:
		if (dx_has_4444) {
			r.res = r.srv = r.rtv = DXGI_FORMAT_B4G4R4A4_UNORM;
			r.srgb = r.rtv_srgb = DXGI_FORMAT_UNKNOWN;
			r.texel = r.vtexel = 2;
			r.one = f == F_X4R4G4B4 ? 8 : 0;
		} else {
			r.conv = f == F_X4R4G4B4 ? DXC_X444 : DXC_4444;
			r.texel = 2;
		}
		break;
	case F_A8:
		r.res = r.srv = r.rtv = DXGI_FORMAT_A8_UNORM;
		r.srgb = r.rtv_srgb = DXGI_FORMAT_UNKNOWN;
		r.texel = r.vtexel = 1;
		break;
	case F_L8:
		r.res = DXGI_FORMAT_R8G8B8A8_TYPELESS;
		r.srv = r.rtv = DXGI_FORMAT_R8G8B8A8_UNORM;
		r.srgb = r.rtv_srgb = DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
		r.conv = DXC_L8, r.texel = 1;
		break;
	case F_A8L8:
		r.res = DXGI_FORMAT_R8G8B8A8_TYPELESS;
		r.srv = r.rtv = DXGI_FORMAT_R8G8B8A8_UNORM;
		r.srgb = r.rtv_srgb = DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
		r.conv = DXC_A8L8, r.texel = 2;
		break;
	case F_A4L4:
		r.res = DXGI_FORMAT_R8G8B8A8_TYPELESS;
		r.srv = r.rtv = DXGI_FORMAT_R8G8B8A8_UNORM;
		r.srgb = r.rtv_srgb = DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
		r.conv = DXC_A4L4, r.texel = 1;
		break;
	case F_L16:
		r.res = r.srv = r.rtv = DXGI_FORMAT_R16G16B16A16_UNORM;
		r.srgb = r.rtv_srgb = DXGI_FORMAT_UNKNOWN;
		r.conv = DXC_L16, r.texel = 2, r.vtexel = 8;
		break;
	case F_V8U8:
		r.res = r.srv = r.rtv = DXGI_FORMAT_R8G8_SNORM;
		r.srgb = r.rtv_srgb = DXGI_FORMAT_UNKNOWN;
		r.texel = r.vtexel = 2, r.one = 4 | 8;
		break;
	case F_Q8W8V8U8:
		r.res = r.srv = r.rtv = DXGI_FORMAT_R8G8B8A8_SNORM;
		r.srgb = r.rtv_srgb = DXGI_FORMAT_UNKNOWN;
		break;
	case F_V16U16:
		r.res = r.srv = r.rtv = DXGI_FORMAT_R16G16_SNORM;
		r.srgb = r.rtv_srgb = DXGI_FORMAT_UNKNOWN;
		r.one = 4 | 8;
		break;
	case F_G16R16:
		r.res = r.srv = r.rtv = DXGI_FORMAT_R16G16_UNORM;
		r.srgb = r.rtv_srgb = DXGI_FORMAT_UNKNOWN;
		r.one = 4 | 8;
		break;
	case F_A16B16G16R16:
		r.res = r.srv = r.rtv = DXGI_FORMAT_R16G16B16A16_UNORM;
		r.srgb = r.rtv_srgb = DXGI_FORMAT_UNKNOWN;
		r.texel = r.vtexel = 8;
		break;
	case F_A2B10G10R10:
		r.res = r.srv = r.rtv = DXGI_FORMAT_R10G10B10A2_UNORM;
		r.srgb = r.rtv_srgb = DXGI_FORMAT_UNKNOWN;
		break;
	case F_A2R10G10B10:
		/* DXGI has no BGR 10:10:10:2 */
		r.res = r.srv = r.rtv = DXGI_FORMAT_R10G10B10A2_UNORM;
		r.srgb = r.rtv_srgb = DXGI_FORMAT_UNKNOWN;
		r.conv = DXC_ARGB10;
		break;
	case F_R16F:
		r.res = r.srv = r.rtv = DXGI_FORMAT_R16_FLOAT;
		r.srgb = r.rtv_srgb = DXGI_FORMAT_UNKNOWN;
		r.texel = r.vtexel = 2, r.one = 2 | 4 | 8;
		break;
	case F_G16R16F:
		r.res = r.srv = r.rtv = DXGI_FORMAT_R16G16_FLOAT;
		r.srgb = r.rtv_srgb = DXGI_FORMAT_UNKNOWN;
		r.one = 4 | 8;
		break;
	case F_A16B16G16R16F:
		r.res = r.srv = r.rtv = DXGI_FORMAT_R16G16B16A16_FLOAT;
		r.srgb = r.rtv_srgb = DXGI_FORMAT_UNKNOWN;
		r.texel = r.vtexel = 8;
		break;
	case F_R32F:
		r.res = r.srv = r.rtv = DXGI_FORMAT_R32_FLOAT;
		r.srgb = r.rtv_srgb = DXGI_FORMAT_UNKNOWN;
		r.one = 2 | 4 | 8;
		break;
	case F_G32R32F:
		r.res = r.srv = r.rtv = DXGI_FORMAT_R32G32_FLOAT;
		r.srgb = r.rtv_srgb = DXGI_FORMAT_UNKNOWN;
		r.texel = r.vtexel = 8, r.one = 4 | 8;
		break;
	case F_A32B32G32R32F:
		r.res = r.srv = r.rtv = DXGI_FORMAT_R32G32B32A32_FLOAT;
		r.srgb = r.rtv_srgb = DXGI_FORMAT_UNKNOWN;
		r.texel = r.vtexel = 16;
		break;
	case F_DXT1:
		r.res = DXGI_FORMAT_BC1_TYPELESS;
		r.srv = DXGI_FORMAT_BC1_UNORM;
		r.srgb = DXGI_FORMAT_BC1_UNORM_SRGB;
		r.rtv = r.rtv_srgb = DXGI_FORMAT_UNKNOWN, r.block = 8;
		break;
	case F_DXT2:
	case F_DXT3:
		r.res = DXGI_FORMAT_BC2_TYPELESS;
		r.srv = DXGI_FORMAT_BC2_UNORM;
		r.srgb = DXGI_FORMAT_BC2_UNORM_SRGB;
		r.rtv = r.rtv_srgb = DXGI_FORMAT_UNKNOWN, r.block = 16;
		break;
	case F_DXT4:
	case F_DXT5:
		r.res = DXGI_FORMAT_BC3_TYPELESS;
		r.srv = DXGI_FORMAT_BC3_UNORM;
		r.srgb = DXGI_FORMAT_BC3_UNORM_SRGB;
		r.rtv = r.rtv_srgb = DXGI_FORMAT_UNKNOWN, r.block = 16;
		break;
	case F_ATI1:
		r.res = r.srv = DXGI_FORMAT_BC4_UNORM;
		r.srgb = r.rtv = r.rtv_srgb = DXGI_FORMAT_UNKNOWN, r.block = 8;
		break;
	case F_ATI2:
		r.res = r.srv = DXGI_FORMAT_BC5_UNORM;
		r.srgb = r.rtv = r.rtv_srgb = DXGI_FORMAT_UNKNOWN, r.block = 16;
		break;
	case F_D16:
	case F_D16_LOCKABLE:
	case F_DF16:
		r.res = DXGI_FORMAT_R16_TYPELESS, r.rtv = DXGI_FORMAT_D16_UNORM;
		r.srv = DXGI_FORMAT_R16_UNORM;
		r.srgb = r.rtv_srgb = DXGI_FORMAT_UNKNOWN;
		r.texel = r.vtexel = 2, r.depth = 1;
		r.depth_read = f == F_DF16;
		break;
	case F_D32:
	case F_D32F_LOCKABLE:
		r.res = DXGI_FORMAT_R32_TYPELESS, r.rtv = DXGI_FORMAT_D32_FLOAT;
		r.srv = DXGI_FORMAT_R32_FLOAT;
		r.srgb = r.rtv_srgb = DXGI_FORMAT_UNKNOWN;
		r.depth = 1;
		break;
	case F_D24FS8:
		r.res = DXGI_FORMAT_R32G8X24_TYPELESS;
		r.rtv = DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
		r.srv = DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
		r.srgb = r.rtv_srgb = DXGI_FORMAT_UNKNOWN;
		r.texel = r.vtexel = 8, r.depth = r.stencil = 1;
		break;
	case F_D24S8:
	case F_D24X8:
	case F_D24X4S4:
	case F_D15S1:
	case F_INTZ:
	case F_DF24:
		r.res = DXGI_FORMAT_R24G8_TYPELESS;
		r.rtv = DXGI_FORMAT_D24_UNORM_S8_UINT;
		r.srv = DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
		r.srgb = r.rtv_srgb = DXGI_FORMAT_UNKNOWN;
		r.depth = 1;
		r.stencil = f != F_D24X8 && f != F_DF24;
		r.depth_read = f == F_INTZ || f == F_DF24;
		break;
	default:
		break;
	}
	if (r.conv >= DXC_565 && r.conv <= DXC_X444) {
		r.res = DXGI_FORMAT_B8G8R8A8_TYPELESS;
		r.srv = r.rtv = DXGI_FORMAT_B8G8R8A8_UNORM;
		r.srgb = r.rtv_srgb = DXGI_FORMAT_B8G8R8A8_UNORM_SRGB;
		r.vtexel = 4;
	}
	return r;
}

/* Bits per unit of D3D9's floating depth bias for a depth format. */
static inline float dx_bias_scale(DXGI_FORMAT dsv)
{
	switch (dsv) {
	case DXGI_FORMAT_D16_UNORM:
		return 65536.0f;
	case DXGI_FORMAT_D24_UNORM_S8_UINT:
		return 16777216.0f;
	default:
		/* Float depth: the bias counts 2^-23 at the exponent. */
		return 8388608.0f;
	}
}

/* D3DDECLTYPE to a vertex format; *is_int as SmOpts.attr_int. */
static inline DXGI_FORMAT dx_vertex_format(uint32_t type, uint8_t *is_int)
{
	*is_int = 0;
	switch (type) {
	case 0:
		return DXGI_FORMAT_R32_FLOAT;
	case 1:
		return DXGI_FORMAT_R32G32_FLOAT;
	case 2:
		return DXGI_FORMAT_R32G32B32_FLOAT;
	case 3:
		return DXGI_FORMAT_R32G32B32A32_FLOAT;
	case 4: /* D3DCOLOR: BGRA in memory, read back in D3D9's order */
		return DXGI_FORMAT_B8G8R8A8_UNORM;
	case 5: /* UBYTE4 */
		*is_int = 2;
		return DXGI_FORMAT_R8G8B8A8_UINT;
	case 6:
		*is_int = 1;
		return DXGI_FORMAT_R16G16_SINT;
	case 7:
		*is_int = 1;
		return DXGI_FORMAT_R16G16B16A16_SINT;
	case 8:
		return DXGI_FORMAT_R8G8B8A8_UNORM;
	case 9:
		return DXGI_FORMAT_R16G16_SNORM;
	case 10:
		return DXGI_FORMAT_R16G16B16A16_SNORM;
	case 11:
		return DXGI_FORMAT_R16G16_UNORM;
	case 12:
		return DXGI_FORMAT_R16G16B16A16_UNORM;
	case 13: /* UDEC3 */
		*is_int = 3;
		return DXGI_FORMAT_R32_UINT;
	case 14: /* DEC3N */
		*is_int = 4;
		return DXGI_FORMAT_R32_UINT;
	case 15:
		return DXGI_FORMAT_R16G16_FLOAT;
	case 16:
		return DXGI_FORMAT_R16G16B16A16_FLOAT;
	default:
		return DXGI_FORMAT_UNKNOWN;
	}
}

/* D3DBLEND to D3D10+'s; alpha: for the alpha channel, where colours are
 * not allowed */
static inline int dx_blend(uint32_t f, int alpha)
{
	switch (f) {
	case 3: /* SRCCOLOR */
		return alpha ? 5 : 3;
	case 4:
		return alpha ? 6 : 4;
	case 9: /* DESTCOLOR */
		return alpha ? 7 : 9;
	case 10:
		return alpha ? 8 : 10;
	case 12: /* BOTHSRCALPHA: the source factor */
		return 5;
	case 13:
		return 6;
	case 16: /* SRCCOLOR2 */
		return alpha ? 18 : 16;
	case 17:
		return alpha ? 19 : 17;
	default:
		return f >= 1 && f <= 15 ? (int)f : 2;
	}
}

/* D3DPT and primitive count to a topology (fans become lists) and the
 * vertex or index count */
static inline int dx_topology(uint32_t prim, uint32_t count, uint32_t *n)
{
	switch (prim) {
	case 1:
		*n = count;
		return 1;
	case 2:
		*n = 2 * count;
		return 2;
	case 3:
		*n = count + 1;
		return 3;
	case 5:
		*n = count + 2;
		return 5;
	case 6:
		*n = 3 * count;
		return 4;
	default:
		*n = 3 * count;
		return 4;
	}
}

/* Rows of D3D9's bytes to the resource's (the DXC_* conversions). */
static inline void dx_convert_row(int conv, const uint8_t *s, uint8_t *d,
				  uint32_t w)
{
	switch (conv) {
	case DXC_L8:
		for (uint32_t x = 0; x < w; ++x)
			d[4 * x] = d[4 * x + 1] = d[4 * x + 2] = s[x],
				  d[4 * x + 3] = 255;
		break;
	case DXC_A8L8:
		for (uint32_t x = 0; x < w; ++x)
			d[4 * x] = d[4 * x + 1] = d[4 * x + 2] = s[2 * x],
				  d[4 * x + 3] = s[2 * x + 1];
		break;
	case DXC_A4L4:
		for (uint32_t x = 0; x < w; ++x) {
			uint8_t l = (uint8_t)((s[x] & 15) * 17);

			d[4 * x] = d[4 * x + 1] = d[4 * x + 2] = l;
			d[4 * x + 3] = (uint8_t)((s[x] >> 4) * 17);
		}
		break;
	case DXC_L16:
		for (uint32_t x = 0; x < w; ++x) {
			uint16_t *o = (uint16_t *)d + 4 * x, l;

			memcpy(&l, s + 2 * x, 2);
			o[0] = o[1] = o[2] = l, o[3] = 0xFFFF;
		}
		break;
	case DXC_565:
		convert_row(CONV_565, s, d, w);
		break;
	case DXC_X555:
		convert_row(CONV_X555, s, d, w);
		break;
	case DXC_1555:
		convert_row(CONV_1555, s, d, w);
		break;
	case DXC_4444:
		convert_row(CONV_4444, s, d, w);
		break;
	case DXC_X444:
		convert_row(CONV_X444, s, d, w);
		break;
	case DXC_ARGB10:
		for (uint32_t x = 0; x < w; ++x) {
			uint32_t v;

			memcpy(&v, s + 4 * x, 4);
			v = (v & 0xC00FFC00u) | ((v >> 20) & 0x3FFu) |
			    ((v & 0x3FFu) << 20);
			memcpy(d + 4 * x, &v, 4);
		}
		break;
	default:
		memcpy(d, s, (size_t)w * 4);
		break;
	}
}
