/*
 * Direct3D 9 shader bytecode to HLSL for Shader Model 5.0. See sm_hlsl.h.
 *
 * This is sm_glsl.c with an HLSL emitter: the parsing, the register model
 * and every D3D9 rule are the same, so a fix to one belongs in the others.
 * The bytecode is parsed into instructions, then written out as
 * straight-line HLSL over register arrays (r[], v[], o[]) that the
 * compiler scalarises. Every D3D instruction becomes one block computing a
 * float4 and storing it through the destination's write mask. Flow control
 * maps onto HLSL's; subroutines (call, callnz, label) are inlined at each
 * call.
 *
 * Token layout (the D3D9 DDK, "Shader Code Tokens"):
 *   instruction  opcode 0-15, controls 16-23, length 24-27, predicated 28
 *   destination  register 0-10, type 28-30 | 11-12 (<< 3), relative 13,
 *                write mask 16-19, modifiers 20-23 (saturate 1, partial
 *                precision 2, centroid 4), bit 31 set
 *   source       register and type as above, relative 13 (an address
 *                token follows), swizzle 16-23, modifier 24-27, bit 31 set
 */
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#include "sm_hlsl.h"

#define ARRAY_SIZE(a) (sizeof(a) / sizeof((a)[0]))

/* register types (D3DSHADER_PARAM_REGISTER_TYPE) */
enum {
	R_TEMP = 0,
	R_INPUT = 1,
	R_CONST = 2,
	R_ADDR = 3, /* vertex: a0; pixel: t# (TEXTURE) */
	R_RASTOUT = 4,
	R_ATTROUT = 5,
	R_OUTPUT = 6, /* vertex 3.0: o#; earlier: oT# (TEXCRDOUT) */
	R_CONSTINT = 7,
	R_COLOROUT = 8,
	R_DEPTHOUT = 9,
	R_SAMPLER = 10,
	R_CONST2 = 11,
	R_CONST3 = 12,
	R_CONST4 = 13,
	R_CONSTBOOL = 14,
	R_LOOP = 15,
	R_TEMPFLOAT16 = 16,
	R_MISCTYPE = 17,
	R_LABEL = 18,
	R_PREDICATE = 19,
};

/* opcodes (D3DSHADER_INSTRUCTION_OPCODE_TYPE) */
enum {
	OP_NOP = 0,
	OP_MOV,
	OP_ADD,
	OP_SUB,
	OP_MAD,
	OP_MUL,
	OP_RCP,
	OP_RSQ,
	OP_DP3,
	OP_DP4,
	OP_MIN,
	OP_MAX,
	OP_SLT,
	OP_SGE,
	OP_EXP,
	OP_LOG,
	OP_LIT,
	OP_DST,
	OP_LRP,
	OP_FRC,
	OP_M4x4,
	OP_M4x3,
	OP_M3x4,
	OP_M3x3,
	OP_M3x2,
	OP_CALL,
	OP_CALLNZ,
	OP_LOOP,
	OP_RET,
	OP_ENDLOOP,
	OP_LABEL,
	OP_DCL,
	OP_POW,
	OP_CRS,
	OP_SGN,
	OP_ABS,
	OP_NRM,
	OP_SINCOS,
	OP_REP,
	OP_ENDREP,
	OP_IF,
	OP_IFC,
	OP_ELSE,
	OP_ENDIF,
	OP_BREAK,
	OP_BREAKC,
	OP_MOVA,
	OP_DEFB,
	OP_DEFI,
	OP_TEXCOORD = 64,
	OP_TEXKILL = 65,
	OP_TEX = 66,
	OP_EXPP = 78,
	OP_LOGP = 79,
	OP_CND = 80,
	OP_DEF = 81,
	OP_CMP = 88,
	OP_BEM = 89,
	OP_DP2ADD = 90,
	OP_DSX = 91,
	OP_DSY = 92,
	OP_TEXLDD = 93,
	OP_SETP = 94,
	OP_TEXLDL = 95,
	OP_BREAKP = 96,
	OP_PHASE = 0xFFFD,
	OP_COMMENT = 0xFFFE,
	OP_END = 0xFFFF,
};

struct param {
	uint32_t reg, type, mask, mod, swz;
	int rel; /* relative addressing */
	uint32_t rel_type, rel_reg, rel_comp;
};

struct ins {
	uint32_t op, ctl, pred;
	struct param dst, p, src[4];
	unsigned int nsrc;
	int has_dst;
};

#define MAX_INS 8192
#define MAX_DEF 256

struct ctx {
	SmInfo *info;
	const SmOpts *opts;
	struct ins *ins;
	unsigned int nins;
	/* def, defi, defb */
	struct {
		uint32_t reg;
		float v[4];
	} fdef[MAX_DEF];
	unsigned int nfdef;
	struct {
		uint32_t reg;
		int32_t v[4];
	} idef[16];
	unsigned int nidef;
	struct {
		uint32_t reg, v;
	} bdef[16];
	unsigned int nbdef;
	uint8_t out_used[16]; /* vs 3.0: o# declared */
	SmDecl out_decl[16]; /* vs 3.0: o# -> semantic */
	SmDecl in_decl[16]; /* v# -> semantic (both stages) */
	uint8_t in_used[16];
	uint8_t in_centroid[16]; /* ps: v# declared _centroid */
	uint8_t tex_used[8]; /* ps 2: t# read */
	uint8_t tex_centroid[8];
	uint8_t rel_const; /* c[] read with relative addressing */
	uint8_t vpos, vface;
	char *out;
	size_t cap, len;
	int overflow;
	char *err;
	size_t errcap;
	int failed;
	int depth; /* indentation */
	int loops; /* nesting */
	int loop_id; /* unique loop variables */
	int loop_ids[64]; /* the id of each open loop, by nesting */
	int inline_depth;
};

static void emit(struct ctx *c, const char *fmt, ...)
{
	va_list ap;
	int n;

	if (c->len >= c->cap) {
		c->overflow = 1;
		return;
	}
	va_start(ap, fmt);
	n = vsnprintf(c->out + c->len, c->cap - c->len, fmt, ap);
	va_end(ap);
	if (n < 0 || (size_t)n >= c->cap - c->len) {
		c->overflow = 1;
		c->len = c->cap;
		return;
	}
	c->len += (size_t)n;
}

static void line(struct ctx *c, const char *fmt, ...)
{
	char buf[2048];
	va_list ap;

	va_start(ap, fmt);
	vsnprintf(buf, sizeof(buf), fmt, ap);
	va_end(ap);
	emit(c, "%*s%s\n", 4 * (c->depth + 1), "", buf);
}

static void fail(struct ctx *c, const char *fmt, ...)
{
	va_list ap;

	if (c->failed)
		return;
	c->failed = 1;
	if (c->err && c->errcap) {
		va_start(ap, fmt);
		vsnprintf(c->err, c->errcap, fmt, ap);
		va_end(ap);
	}
}

static SmDecl decl(unsigned int usage, unsigned int index, unsigned int reg)
{
	SmDecl d = { (uint8_t)usage, (uint8_t)index, (uint8_t)reg, 1 };

	return d;
}

/* --- parsing ------------------------------------------------------------ */

static uint32_t reg_type(uint32_t t)
{
	return ((t >> 28) & 7u) | ((t >> 8) & 0x18u);
}

static const uint32_t *parse_param(const uint32_t *p, const uint32_t *end,
				   struct param *out, int dst, int sm3)
{
	uint32_t t, a;

	memset(out, 0, sizeof(*out));
	if (p >= end)
		return NULL;
	t = *p++;
	out->reg = t & 0x7FF;
	out->type = reg_type(t);
	out->rel = (t >> 13) & 1;
	if (dst) {
		out->mask = (t >> 16) & 0xF;
		out->mod = (t >> 20) & 0xF;
		out->swz = 0xE4;
	} else {
		out->swz = (t >> 16) & 0xFF;
		out->mod = (t >> 24) & 0xF;
		out->mask = 0xF;
	}
	if (!out->rel)
		return p;
	if (sm3 || !dst) {
		if (p >= end)
			return NULL;
		a = *p++;
		out->rel_type = reg_type(a);
		out->rel_reg = a & 0x7FF;
		out->rel_comp = (a >> 16) & 3; /* the replicated component */
	} else {
		out->rel_type = R_ADDR;
	}
	return p;
}

static int op_has_dst(uint32_t op)
{
	switch (op) {
	case OP_NOP:
	case OP_CALL:
	case OP_CALLNZ:
	case OP_LOOP:
	case OP_RET:
	case OP_ENDLOOP:
	case OP_LABEL:
	case OP_REP:
	case OP_ENDREP:
	case OP_IF:
	case OP_IFC:
	case OP_ELSE:
	case OP_ENDIF:
	case OP_BREAK:
	case OP_BREAKC:
	case OP_BREAKP:
	case OP_PHASE:
		return 0;
	default:
		return 1;
	}
}

static void parse_dcl(struct ctx *c, const uint32_t *p, const struct param *d)
{
	SmInfo *info = c->info;
	int sm3 = info->major >= 3;
	uint32_t usage = p[0] & 0x1F, index = (p[0] >> 16) & 0xF;
	uint32_t r = d->reg;
	int centroid = (d->mod & 4) != 0;

	if (d->type == R_SAMPLER && r < 16) {
		info->sampler[r] = (uint8_t)((p[0] >> 27) & 0xF);
	} else if (d->type == R_INPUT && r < 16) {
		c->in_decl[r] =
			decl((uint8_t)usage, (uint8_t)index, (uint8_t)r);
		if (info->pixel && !sm3) /* ps 2: v# are colours */
			c->in_decl[r] = decl(SM_COLOR, (uint8_t)r, (uint8_t)r);
		c->in_used[r] = 1;
		c->in_centroid[r] = (uint8_t)centroid;
	} else if (d->type == R_ADDR && info->pixel && r < 8) { /* ps 2: t# */
		c->tex_used[r] = 1;
		c->tex_centroid[r] = (uint8_t)centroid;
	} else if (d->type == R_OUTPUT && sm3 && !info->pixel && r < 16) {
		c->out_decl[r] =
			decl((uint8_t)usage, (uint8_t)index, (uint8_t)r);
		c->out_used[r] = 1;
	} else if (d->type == R_MISCTYPE) {
		if (r == 0)
			c->vpos = 1;
		else
			c->vface = 1;
	}
}

static void parse_def(struct ctx *c, uint32_t op, const uint32_t *p,
		      const uint32_t *next, int sm3)
{
	struct param d;

	parse_param(p, next, &d, 1, sm3);
	if (op == OP_DEF && c->nfdef < MAX_DEF) {
		c->fdef[c->nfdef].reg = d.reg;
		memcpy(c->fdef[c->nfdef].v, p + 1, 16);
		c->nfdef++;
	} else if (op == OP_DEFI && c->nidef < 16) {
		c->idef[c->nidef].reg = d.reg;
		memcpy(c->idef[c->nidef].v, p + 1, 16);
		c->nidef++;
	} else if (op == OP_DEFB && c->nbdef < 16) {
		c->bdef[c->nbdef].reg = d.reg;
		c->bdef[c->nbdef].v = p[1];
		c->nbdef++;
	}
}

/* Records what an instruction reads and writes, for the interface. */
static void note_registers(struct ctx *c, const struct ins *in)
{
	SmInfo *info = c->info;
	int sm3 = info->major >= 3;
	unsigned int s;

	for (s = 0; s < in->nsrc; ++s) {
		const struct param *sp = &in->src[s];

		if (sp->type == R_CONST && sp->rel)
			c->rel_const = 1;
		if (info->pixel && !sm3 && sp->type == R_ADDR && sp->reg < 8)
			c->tex_used[sp->reg] = 1;
		if (info->pixel && !sm3 && sp->type == R_INPUT && sp->reg < 2 &&
		    !c->in_used[sp->reg]) {
			c->in_decl[sp->reg] = decl(SM_COLOR, (uint8_t)sp->reg,
						   (uint8_t)sp->reg);
			c->in_used[sp->reg] = 1;
		}
		if (sp->type == R_MISCTYPE) {
			if (sp->reg)
				c->vface = 1;
			else
				c->vpos = 1;
		}
	}
	if (!in->has_dst || !info->pixel)
		return;
	if (in->dst.type == R_COLOROUT)
		info->color_outputs |= (uint8_t)(1u << (in->dst.reg & 3));
	if (in->dst.type == R_DEPTHOUT)
		info->writes_depth = 1;
}

static int parse_ins(struct ctx *c, struct ins *in, const uint32_t *p,
		     const uint32_t *next, int sm3)
{
	const uint32_t *q = p;

	in->has_dst = op_has_dst(in->op);
	if (in->has_dst) {
		q = parse_param(q, next, &in->dst, 1, sm3);
		if (!q) {
			fail(c, "bad destination (op %u)", in->op);
			return 0;
		}
	}
	if (in->pred) {
		q = parse_param(q, next, &in->p, 0, sm3);
		if (!q) {
			fail(c, "bad predicate (op %u)", in->op);
			return 0;
		}
	}
	while (q && q < next && in->nsrc < 4)
		q = parse_param(q, next, &in->src[in->nsrc++], 0, sm3);
	if (!q) {
		fail(c, "bad source (op %u)", in->op);
		return 0;
	}
	note_registers(c, in);
	return 1;
}

static int parse(struct ctx *c, const uint32_t *tok, size_t n)
{
	SmInfo *info = c->info;
	uint32_t ver = tok[0];
	const uint32_t *end = tok + n;
	const uint32_t *p = tok + 1;
	uint32_t h = 2166136261u;
	int sm3;
	size_t i;

	info->pixel = (ver >> 16) == 0xFFFF;
	info->major = (ver >> 8) & 0xFF;
	info->minor = ver & 0xFF;
	if (info->major < 2 || info->major > 3) {
		fail(c, "shader model %u.%u is not supported", info->major,
		     info->minor);
		return 0;
	}
	sm3 = info->major >= 3;
	for (i = 0; i < n; ++i)
		h = (h ^ tok[i]) * 16777619u;
	info->hash = h;
	while (p < end) {
		uint32_t t = *p++;
		uint32_t op = t & 0xFFFF;
		const uint32_t *next = p + ((t >> 24) & 0xF);
		struct ins *in;

		if (t == 0x0000FFFFu)
			return 1;
		if (op == OP_COMMENT) {
			p += (t >> 16) & 0x7FFF;
			continue;
		}
		if (next > end) {
			fail(c, "truncated instruction");
			return 0;
		}
		if (op == OP_DCL) {
			struct param d;

			if (!parse_param(p + 1, next, &d, 1, sm3)) {
				fail(c, "bad dcl");
				return 0;
			}
			parse_dcl(c, p, &d);
			p = next;
			continue;
		}
		if (op == OP_DEF || op == OP_DEFI || op == OP_DEFB) {
			parse_def(c, op, p, next, sm3);
			p = next;
			continue;
		}
		if (c->nins >= MAX_INS) {
			fail(c, "too many instructions");
			return 0;
		}
		in = &c->ins[c->nins];
		memset(in, 0, sizeof(*in));
		in->op = op;
		in->ctl = (t >> 16) & 0xFF;
		in->pred = (t >> 28) & 1;
		if (!parse_ins(c, in, p, next, sm3))
			return 0;
		c->nins++;
		p = next;
	}
	fail(c, "no END token");
	return 0;
}

/* --- the stage interface ------------------------------------------------ */

static const char *const usage_names[] = {
	"POSITION", "BLENDWEIGHT", "BLENDINDICES", "NORMAL",	 "PSIZE",
	"TEXCOORD", "TANGENT",	   "BINORMAL",	   "TESSFACTOR", "POSITIONT",
	"COLOR",    "FOG",	   "DEPTH",	   "SAMPLE",
};

const char *sm_hlsl_semantic(unsigned int usage)
{
	return usage < 14 ? usage_names[usage] : "UNKNOWN";
}

int sm_hlsl_location(unsigned int usage, unsigned int index)
{
	switch (usage) {
	case SM_TEXCOORD:
		return index < 16 ? (int)index : -1;
	case SM_COLOR:
		return index < 4 ? 16 + (int)index : -1;
	case SM_FOG:
		return index == 0 ? 20 : -1;
	case SM_NORMAL:
		return index < 2 ? 21 + (int)index : -1;
	case SM_TANGENT:
		return index == 0 ? 23 : -1;
	case SM_BINORMAL:
		return index == 0 ? 24 : -1;
	case SM_POSITION:
		return index >= 1 && index <= 2 ? 24 + (int)index : -1;
	case SM_BLENDWEIGHT:
		return index == 0 ? 27 : -1;
	case SM_BLENDINDICES:
		return index == 0 ? 28 : -1;
	case SM_DEPTH:
		return index == 0 ? 29 : -1;
	default:
		return -1;
	}
}

/* The semantic of a slot, the inverse of sm_hlsl_location. */
static void slot_semantic(int loc, char out[24])
{
	static const struct {
		uint8_t first, usage, base;
	} t[] = {
		{ 0, SM_TEXCOORD, 0 },	    { 16, SM_COLOR, 0 },
		{ 20, SM_FOG, 0 },	    { 21, SM_NORMAL, 0 },
		{ 23, SM_TANGENT, 0 },	    { 24, SM_BINORMAL, 0 },
		{ 25, SM_POSITION, 1 },	    { 27, SM_BLENDWEIGHT, 0 },
		{ 28, SM_BLENDINDICES, 0 }, { 29, SM_DEPTH, 0 },
	};
	int i = (int)(ARRAY_SIZE(t)) - 1;

	while (i > 0 && loc < t[i].first)
		i--;
	snprintf(out, 24, "%s%d", usage_names[t[i].usage],
		 t[i].base + loc - t[i].first);
}

static int extra_slot(const SmDecl *d)
{
	if ((d->usage == SM_POSITION && d->index == 0) || d->usage == SM_PSIZE)
		return -1;
	return sm_hlsl_location(d->usage, d->index);
}

int sm_hlsl_last_location(const SmInfo *info, const SmOpts *opts)
{
	const SmDecl *list = info->pixel ? info->in : info->out;
	unsigned int n = info->pixel ? info->nin : info->nout;
	int last = -1;
	unsigned int i;

	for (i = 0; i < n; ++i)
		if (extra_slot(&list[i]) > last)
			last = extra_slot(&list[i]);
	if (!info->pixel && opts)
		for (i = 0; i < opts->nvs_extra; ++i)
			if (extra_slot(&opts->vs_extra[i]) > last)
				last = extra_slot(&opts->vs_extra[i]);
	return last;
}

/* --- expressions -------------------------------------------------------- */

static const char *comp(unsigned int i)
{
	static const char *const c[4] = { "x", "y", "z", "w" };

	return c[i & 3];
}

static void swizzle_str(uint32_t swz, char out[6])
{
	int i;

	out[0] = '.';
	for (i = 0; i < 4; ++i)
		out[1 + i] = "xyzw"[(swz >> (2 * i)) & 3];
	out[5] = 0;
}

static int find_fdef(const struct ctx *c, uint32_t reg)
{
	int i;

	for (i = (int)c->nfdef - 1; i >= 0; --i)
		if (c->fdef[i].reg == reg)
			return i;
	return -1;
}

/*
 * A float as an HLSL float literal. %.9g round-trips a float; the f suffix
 * keeps the compiler from folding it at double precision. Infinities and
 * NaN go in as their bits.
 */
static void fnum(float f, char out[48])
{
	if (isnan(f)) {
		snprintf(out, 48, "asfloat(0x7fc00000u)");
	} else if (isinf(f)) {
		snprintf(out, 48, "asfloat(%s)",
			 f > 0 ? "0x7f800000u" : "0xff800000u");
	} else {
		snprintf(out, 48, "%.9g", f);
		if (!strpbrk(out, ".e"))
			strcat(out, ".0");
		strcat(out, "f");
	}
}

static void vec4_lit(const float v[4], char *out, size_t cap)
{
	char a[48], b[48], d[48], e[48];

	fnum(v[0], a);
	fnum(v[1], b);
	fnum(v[2], d);
	fnum(v[3], e);
	snprintf(out, cap, "float4(%s, %s, %s, %s)", a, b, d, e);
}

static unsigned int nconst(const struct ctx *c)
{
	return c->info->pixel ? 224 : 256;
}

static void const_expr(struct ctx *c, const struct param *p, const char *rel,
		       char *out, size_t cap)
{
	uint32_t reg = p->reg;
	int d;

	if (p->type == R_CONST2)
		reg += 2048;
	else if (p->type == R_CONST3)
		reg += 4096;
	else if (p->type == R_CONST4)
		reg += 6144;
	if (p->rel) {
		snprintf(out, cap, "C(%s%u)", rel, reg);
		return;
	}
	d = find_fdef(c, reg);
	if (d >= 0)
		vec4_lit(c->fdef[d].v, out, cap);
	else if (reg < nconst(c))
		snprintf(out, cap, "c[%u]", reg);
	else
		snprintf(out, cap, "(float4)0"); /* past the constants */
}

/* The base register expression, unswizzled: a float4, or a bool for b#. */
static void reg_expr(struct ctx *c, const struct param *p, char *out,
		     size_t cap)
{
	char rel[64] = "";

	if (p->rel && p->rel_type == R_LOOP)
		snprintf(rel, sizeof(rel), "aL + ");
	else if (p->rel)
		snprintf(rel, sizeof(rel), "a0.%s + ", comp(p->rel_comp));
	switch (p->type) {
	case R_TEMP:
	case R_TEMPFLOAT16:
		if (p->reg >= 32)
			fail(c, "temporary r%u", p->reg);
		snprintf(out, cap, "r[%u]", p->reg & 31);
		break;
	case R_INPUT:
		if (p->rel)
			snprintf(out, cap, "v[clamp(%s%u, 0, 15)]", rel,
				 p->reg);
		else
			snprintf(out, cap, "v[%u]", p->reg & 15);
		break;
	case R_CONST:
	case R_CONST2:
	case R_CONST3:
	case R_CONST4:
		const_expr(c, p, rel, out, cap);
		break;
	case R_ADDR:
		if (c->info->pixel) /* ps 2: texture coordinates */
			snprintf(out, cap, "tc[%u]", p->reg & 7);
		else
			snprintf(out, cap, "(float4)a0");
		break;
	case R_CONSTINT:
		snprintf(out, cap, "(float4)I(%u)", p->reg);
		break;
	case R_CONSTBOOL:
		snprintf(out, cap, "B(%u)", p->reg);
		break;
	case R_LOOP:
		snprintf(out, cap, "(float4)aL");
		break;
	case R_SAMPLER:
		snprintf(out, cap, "sm%u", p->reg);
		break;
	case R_MISCTYPE:
		snprintf(out, cap, p->reg ? "vface" : "vpos");
		break;
	case R_PREDICATE:
		snprintf(out, cap, "(float4)p0");
		break;
	case R_OUTPUT:
		snprintf(out, cap, "o[%u]", p->reg & 15);
		break;
	case R_COLOROUT:
		snprintf(out, cap, "oC[%u]", p->reg & 3);
		break;
	default:
		fail(c, "source register type %u", p->type);
		snprintf(out, cap, "(float4)0");
	}
}

/*
 * A source operand as a float4 expression: register, swizzle, modifier. The
 * not modifier (13, on a predicate or bool) is left to the instruction that
 * reads it.
 */
static void src_expr(struct ctx *c, const struct param *p, char *out,
		     size_t cap)
{
	char base[160], sw[6], v[200];

	reg_expr(c, p, base, sizeof(base));
	if (p->type == R_CONSTBOOL || p->type == R_SAMPLER) {
		snprintf(out, cap, "%s", base);
		return;
	}
	swizzle_str(p->swz, sw);
	snprintf(v, sizeof(v), "(%s)%s", base, p->swz == 0xE4 ? "" : sw);
	switch (p->mod) {
	case 0:
	case 13:
		snprintf(out, cap, "%s", v);
		break;
	case 1:
		snprintf(out, cap, "(-%s)", v);
		break;
	case 2:
		snprintf(out, cap, "(%s - 0.5f)", v);
		break;
	case 3:
		snprintf(out, cap, "(-(%s - 0.5f))", v);
		break;
	case 4:
		snprintf(out, cap, "(2.0f * %s - 1.0f)", v);
		break;
	case 5:
		snprintf(out, cap, "(-(2.0f * %s - 1.0f))", v);
		break;
	case 6:
		snprintf(out, cap, "(1.0f - %s)", v);
		break;
	case 7:
		snprintf(out, cap, "(2.0f * %s)", v);
		break;
	case 8:
		snprintf(out, cap, "(-2.0f * %s)", v);
		break;
	case 11:
		snprintf(out, cap, "abs(%s)", v);
		break;
	case 12:
		snprintf(out, cap, "(-abs(%s))", v);
		break;
	default:
		fail(c, "source modifier %u", p->mod);
		snprintf(out, cap, "%s", v);
	}
}

/* The destination register as an lvalue. */
static void dst_lvalue(struct ctx *c, const struct param *d, char *out,
		       size_t cap)
{
	SmInfo *info = c->info;

	switch (d->type) {
	case R_TEMP:
	case R_TEMPFLOAT16:
		if (d->reg >= 32)
			fail(c, "temporary r%u", d->reg);
		snprintf(out, cap, "r[%u]", d->reg & 31);
		break;
	case R_ADDR:
		/* vs: mov a0, rounded into a0 after the store */
		snprintf(out, cap, info->pixel ? "tc[%u]" : "a0f", d->reg & 7);
		break;
	case R_RASTOUT:
		snprintf(out, cap,
			 d->reg == 0 ? "oPos" :
			 d->reg == 1 ? "oFog" :
				       "oPts");
		break;
	case R_ATTROUT:
		snprintf(out, cap, "oD[%u]", d->reg & 1);
		break;
	case R_OUTPUT:
		if (info->major < 3)
			snprintf(out, cap, "oT[%u]", d->reg & 7);
		else if (d->rel)
			snprintf(out, cap, "o[clamp(aL + %u, 0, 15)]", d->reg);
		else
			snprintf(out, cap, "o[%u]", d->reg & 15);
		break;
	case R_COLOROUT:
		snprintf(out, cap, "oC[%u]", d->reg & 3);
		break;
	case R_DEPTHOUT:
		snprintf(out, cap, "oDepth");
		break;
	case R_PREDICATE:
		snprintf(out, cap, "p0");
		break;
	default:
		fail(c, "destination register type %u", d->type);
		snprintf(out, cap, "r[0]");
	}
}

/*
 * Stores float4 expression val (a bool4 for p0) through the destination's
 * write mask, saturate and predicate.
 */
static void store(struct ctx *c, const struct ins *in, const char *val)
{
	const struct param *d = &in->dst;
	int scalar = d->type == R_DEPTHOUT ||
		     (d->type == R_RASTOUT && d->reg != 0);
	char lv[96];
	int k;

	dst_lvalue(c, d, lv, sizeof(lv));
	if (d->type == R_PREDICATE) {
		line(c, "{ bool4 t = %s;", val);
		for (k = 0; k < 4; ++k)
			if (d->mask & (1u << k))
				line(c, "  p0.%s = t.%s;", comp(k), comp(k));
		line(c, "}");
		return;
	}
	if (d->mod & 1)
		line(c, "{ float4 t = saturate(%s);", val);
	else
		line(c, "{ float4 t = %s;", val);
	for (k = 0; k < 4 && !scalar; ++k) {
		unsigned int pc = (in->p.swz >> (2 * k)) & 3;

		if (!(d->mask & (1u << k)))
			continue;
		if (in->pred)
			line(c, "  if (%sp0.%s) %s.%s = t.%s;",
			     in->p.mod == 13 ? "!" : "", comp(pc), lv, comp(k),
			     comp(k));
		else
			line(c, "  %s.%s = t.%s;", lv, comp(k), comp(k));
	}
	if (scalar)
		line(c, "  %s = t.x;", lv);
	if (d->type == R_ADDR && !c->info->pixel)
		line(c, "  a0 = (int4)floor(a0f + 0.5f);");
	line(c, "}");
}

/* ifc, breakc and setp comparisons */
static const char *cmp_op(uint32_t ctl)
{
	static const char *const ops[8] = { "!=", ">",	"==", ">=",
					    "<",  "!=", "<=", "!=" };

	return ops[ctl & 7];
}

/* A predicate or bool condition: b is src_expr of p, negated by not. */
static void cond_expr(const struct param *p, const char *b, char *out,
		      size_t cap)
{
	int neg = p->mod == 13;

	if (p->type == R_CONSTBOOL)
		snprintf(out, cap, "%s%s", neg ? "!" : "", b);
	else
		snprintf(out, cap, "(%s).x %s 0.0f", b, neg ? "==" : "!=");
}

/* --- instructions ------------------------------------------------------- */

static void translate_range(struct ctx *c, unsigned int from, unsigned int to);

static int label_start(struct ctx *c, uint32_t label)
{
	unsigned int i;

	for (i = 0; i < c->nins; ++i)
		if (c->ins[i].op == OP_LABEL && c->ins[i].nsrc &&
		    c->ins[i].src[0].reg == label)
			return (int)i + 1;
	return -1;
}

static unsigned int label_end(struct ctx *c, unsigned int start)
{
	unsigned int i;

	for (i = start; i < c->nins; ++i)
		if (c->ins[i].op == OP_RET || c->ins[i].op == OP_LABEL)
			return i;
	return c->nins;
}

static void inline_call(struct ctx *c, uint32_t label)
{
	int s = label_start(c, label);

	if (s < 0) {
		fail(c, "call to a missing label %u", label);
		return;
	}
	if (c->inline_depth >= 8) {
		fail(c, "subroutines nest too deep");
		return;
	}
	c->inline_depth++;
	line(c, "{ /* l%u */", label);
	c->depth++;
	translate_range(c, (unsigned int)s, label_end(c, (unsigned int)s));
	c->depth--;
	line(c, "}");
	c->inline_depth--;
}

enum { TS_PLAIN, TS_BIAS, TS_LOD, TS_GRAD };

/*
 * texld and its forms. arg: the bias (TS_BIAS) or level (TS_LOD)
 * expression; ddx, ddy: the gradients (TS_GRAD).
 */
static void texture_sample(struct ctx *c, const struct ins *in,
			   const char *coord, unsigned int s, int mode,
			   const char *arg, const char *ddx, const char *ddy)
{
	unsigned int type = c->info->sampler[s & 15];
	int pixel = c->info->pixel;
	int shadow = pixel && c->opts && (c->opts->shadow_mask >> s) & 1;
	int depth = pixel && c->opts && (c->opts->depth_mask >> s) & 1;
	int vol = type == 3 || type == 4;
	const char *cc = vol ? ".xyz" : ".xy";
	/* channels the format lacks, which D3D9 reads as 1 and D3D11 as 0 */
	unsigned int one = c->opts ? c->opts->tex_one[s & 15] & 15 : 0;
	char t[1200], v[1400];

	if (!type) {
		fail(c, "sampler s%u is not declared", s);
		return;
	}
	if (shadow && !vol) {
		/* The comparison D3D9 drivers make for shadow maps: ref = z. */
		snprintf(
			v, sizeof(v),
			"(float4)tx%u.SampleCmpLevelZero(sm%u, (%s).xy, saturate((%s).z))",
			s, s, coord, coord);
		store(c, in, v);
		return;
	}
	if (mode == TS_GRAD)
		snprintf(t, sizeof(t),
			 "tx%u.SampleGrad(sm%u, (%s)%s, (%s)%s, (%s)%s)", s, s,
			 coord, cc, ddx, cc, ddy, cc);
	else if (mode == TS_LOD)
		snprintf(t, sizeof(t), "tx%u.SampleLevel(sm%u, (%s)%s, %s)", s,
			 s, coord, cc, arg);
	else if (mode == TS_BIAS)
		snprintf(t, sizeof(t), "tx%u.SampleBias(sm%u, (%s)%s, %s)", s,
			 s, coord, cc, arg);
	else if (!pixel) /* no derivatives: level 0 */
		snprintf(t, sizeof(t), "tx%u.SampleLevel(sm%u, (%s)%s, 0.0f)",
			 s, s, coord, cc);
	else if (depth)
		snprintf(t, sizeof(t), "tx%u.Sample(sm%u, (%s)%s)", s, s, coord,
			 cc);
	else
		snprintf(t, sizeof(t),
			 "tx%u.SampleBias(sm%u, (%s)%s, lod_bias[%u].%s)", s, s,
			 coord, cc, (s & 15) >> 2, comp(s));
	/* A depth texture read for its values (INTZ): depth everywhere. */
	if (depth && !vol)
		snprintf(v, sizeof(v), "(float4)%s.x", t);
	else if (one)
		snprintf(v, sizeof(v),
			 "(bool4(%s, %s, %s, %s) ? (float4)1.0f : %s)",
			 one & 1 ? "true" : "false", one & 2 ? "true" : "false",
			 one & 4 ? "true" : "false", one & 8 ? "true" : "false",
			 t);
	else
		snprintf(v, sizeof(v), "%s", t);
	store(c, in, v);
}

static void op_texld(struct ctx *c, const struct ins *in)
{
	char coord[512], a[700];
	unsigned int s = in->src[1].reg;

	src_expr(c, &in->src[0], coord, sizeof(coord));
	if (in->op == OP_TEXLDL) {
		snprintf(a, sizeof(a), "(%s).w", coord);
		texture_sample(c, in, coord, s, TS_LOD, a, NULL, NULL);
	} else if (in->op == OP_TEXLDD) {
		char dx[512], dy[512];

		src_expr(c, &in->src[2], dx, sizeof(dx));
		src_expr(c, &in->src[3], dy, sizeof(dy));
		texture_sample(c, in, coord, s, TS_GRAD, NULL, dx, dy);
	} else if (in->ctl == 1) { /* texldp */
		snprintf(a, sizeof(a), "(%s) / (%s).w", coord, coord);
		texture_sample(c, in, a, s, TS_PLAIN, NULL, NULL, NULL);
	} else if (in->ctl == 2) { /* texldb */
		snprintf(a, sizeof(a), "(%s).w + lod_bias[%u].%s", coord,
			 (s & 15) >> 2, comp(s));
		texture_sample(c, in, coord, s, TS_BIAS, a, NULL, NULL);
	} else {
		texture_sample(c, in, coord, s, TS_PLAIN, NULL, NULL, NULL);
	}
}

static void op_texkill(struct ctx *c, const struct ins *in)
{
	char r[96], cond[256] = "";
	int n = 0, k;

	dst_lvalue(c, &in->dst, r, sizeof(r));
	for (k = 0; k < 4; ++k)
		if (in->dst.mask & (1u << k))
			n += snprintf(cond + n, sizeof(cond) - (size_t)n,
				      "%s%s.%s < 0.0f", n ? " || " : "", r,
				      comp(k));
	line(c, "if (%s) discard;", n ? cond : "false");
}

/*
 * A def constant whose components are all nonzero and finite, read without
 * a modifier that can make 0. Multiplying by it is the same under D3D9's
 * legacy rule and IEEE, so the plain product does.
 */
static int nonzero_literal(const struct ctx *c, const struct param *p)
{
	int d, k;

	if (p->type != R_CONST || p->rel ||
	    (p->mod != 0 && p->mod != 1 && p->mod != 11 && p->mod != 12))
		return 0;
	d = find_fdef(c, p->reg);
	if (d < 0)
		return 0;
	for (k = 0; k < 4; ++k) {
		float f = c->fdef[d].v[(p->swz >> (2 * k)) & 3];

		if (f == 0 || isinf(f) || isnan(f))
			return 0;
	}
	return 1;
}

static int plain_product(const struct ctx *c, const struct ins *in)
{
	return nonzero_literal(c, &in->src[0]) ||
	       (in->nsrc > 1 && nonzero_literal(c, &in->src[1]));
}

static void op_matrix(struct ctx *c, const struct ins *in, const char *s0,
		      char *v, size_t cap)
{
	unsigned int rows = in->op == OP_M4x4 || in->op == OP_M3x4 ? 4 :
			    in->op == OP_M3x2			   ? 2 :
								     3;
	int three = in->op == OP_M3x4 || in->op == OP_M3x3 || in->op == OP_M3x2;
	char row[256];
	int plain = nonzero_literal(c, &in->src[0]);
	int n = snprintf(v, cap, "float4(");
	unsigned int r;

	for (r = 0; r < 4; ++r) {
		struct param p = in->src[1];

		p.reg += r;
		if (r < rows && (plain || nonzero_literal(c, &p))) {
			src_expr(c, &p, row, sizeof(row));
			n += snprintf(v + n, cap - (size_t)n,
				      three ? "dot((%s).xyz, (%s).xyz)" :
					      "dot(%s, %s)",
				      s0, row);
		} else if (r < rows) {
			src_expr(c, &p, row, sizeof(row));
			n += snprintf(v + n, cap - (size_t)n,
				      three ? "Dp3(%s, %s)" : "Dp4(%s, %s)", s0,
				      row);
		} else {
			n += snprintf(v + n, cap - (size_t)n, "0.0f");
		}
		n += snprintf(v + n, cap - (size_t)n, r < 3 ? ", " : ")");
	}
}

/* Flow control. Returns 0 for an instruction that is not flow control. */
static int op_flow(struct ctx *c, const struct ins *in, const char *s0,
		   const char *s1)
{
	char b[256], e[700];
	int id;

	switch (in->op) {
	case OP_IF:
		src_expr(c, &in->src[0], b, sizeof(b));
		cond_expr(&in->src[0], b, e, sizeof(e));
		line(c, "if (%s) {", e);
		c->depth++;
		return 1;
	case OP_IFC:
		line(c, "if ((%s).x %s (%s).x) {", s0, cmp_op(in->ctl), s1);
		c->depth++;
		return 1;
	case OP_ELSE:
		c->depth--;
		line(c, "} else {");
		c->depth++;
		return 1;
	case OP_ENDIF:
		c->depth--;
		line(c, "}");
		return 1;
	case OP_LOOP:
	case OP_REP:
		if (c->loops >= 64) {
			fail(c, "loops nest too deep");
			return 1;
		}
		id = ++c->loop_id;
		c->loop_ids[c->loops++] = id;
		if (in->op == OP_REP) {
			line(c, "{ int R%d = I(%u).x;", id, in->src[0].reg);
			line(c, "[loop] for (int k%d = 0; k%d < R%d; ++k%d) {",
			     id, id, id, id);
		} else {
			line(c,
			     "{ int aL%d = aL; int4 L%d = I(%u); aL = L%d.y;",
			     id, id, in->src[1].reg, id);
			line(c,
			     "[loop] for (int k%d = 0; k%d < L%d.x; ++k%d, aL += L%d.z) {",
			     id, id, id, id, id);
		}
		c->depth++;
		return 1;
	case OP_ENDLOOP:
	case OP_ENDREP:
		if (c->loops <= 0) {
			fail(c, "unbalanced flow control");
			return 1;
		}
		id = c->loop_ids[--c->loops];
		c->depth--;
		line(c, "}");
		if (in->op == OP_ENDLOOP)
			line(c, "aL = aL%d; }", id);
		else
			line(c, "}");
		return 1;
	case OP_BREAK:
		line(c, "break;");
		return 1;
	case OP_BREAKC:
		line(c, "if ((%s).x %s (%s).x) break;", s0, cmp_op(in->ctl),
		     s1);
		return 1;
	case OP_BREAKP:
		cond_expr(&in->src[0], s0, e, sizeof(e));
		line(c, "if (%s) break;", e);
		return 1;
	case OP_CALL:
		inline_call(c, in->src[0].reg);
		return 1;
	case OP_CALLNZ:
		src_expr(c, &in->src[1], b, sizeof(b));
		cond_expr(&in->src[1], b, e, sizeof(e));
		line(c, "if (%s) {", e);
		c->depth++;
		inline_call(c, in->src[0].reg);
		c->depth--;
		line(c, "}");
		return 1;
	case OP_RET:
	case OP_LABEL:
		return 1; /* handled by the range walk */
	default:
		return 0;
	}
}

static int skips_sources(uint32_t op)
{
	switch (op) {
	case OP_LOOP:
	case OP_REP:
	case OP_CALL:
	case OP_CALLNZ:
	case OP_LABEL:
	case OP_IF:
	case OP_TEX:
	case OP_TEXLDL:
	case OP_TEXLDD:
		return 1;
	default:
		return 0;
	}
}

/* Arithmetic. Returns 0 for an instruction that is not arithmetic. */
static int op_math(struct ctx *c, const struct ins *in, const char *s0,
		   const char *s1, const char *s2, char *v, size_t cap)
{
	int plain = plain_product(c, in);

	switch (in->op) {
	case OP_MOV:
		snprintf(v, cap, "%s", s0);
		break;
	case OP_ADD:
		snprintf(v, cap, "%s + %s", s0, s1);
		break;
	case OP_SUB:
		snprintf(v, cap, "%s - %s", s0, s1);
		break;
	case OP_MUL:
		snprintf(v, cap, plain ? "%s * %s" : "M(%s, %s)", s0, s1);
		break;
	case OP_MAD:
		snprintf(v, cap, plain ? "%s * %s + %s" : "Mad(%s, %s, %s)", s0,
			 s1, s2);
		break;
	case OP_MIN:
		snprintf(v, cap, "min(%s, %s)", s0, s1);
		break;
	case OP_MAX:
		snprintf(v, cap, "max(%s, %s)", s0, s1);
		break;
	case OP_SLT:
		snprintf(v, cap, "(float4)(%s < %s)", s0, s1);
		break;
	case OP_SGE:
		snprintf(v, cap, "(float4)(%s >= %s)", s0, s1);
		break;
	case OP_DP3:
		snprintf(v, cap,
			 plain ? "(float4)dot((%s).xyz, (%s).xyz)" :
				 "(float4)Dp3(%s, %s)",
			 s0, s1);
		break;
	case OP_DP4:
		snprintf(v, cap,
			 plain ? "(float4)dot(%s, %s)" : "(float4)Dp4(%s, %s)",
			 s0, s1);
		break;
	case OP_RCP:
		snprintf(v, cap, "(float4)Rcp((%s).x)", s0);
		break;
	case OP_RSQ:
		snprintf(v, cap, "(float4)rsqrt(abs((%s).x))", s0);
		break;
	case OP_EXP:
	case OP_EXPP:
		snprintf(v, cap, "(float4)exp2((%s).x)", s0);
		break;
	case OP_LOG:
	case OP_LOGP:
		snprintf(v, cap, "(float4)log2(abs((%s).x))", s0);
		break;
	case OP_POW:
		snprintf(v, cap, "(float4)Pow((%s).x, (%s).x)", s0, s1);
		break;
	case OP_FRC:
		snprintf(v, cap, "frac(%s)", s0);
		break;
	case OP_ABS:
		snprintf(v, cap, "abs(%s)", s0);
		break;
	case OP_SGN:
		snprintf(v, cap, "(float4)sign(%s)", s0);
		break;
	case OP_NRM:
		snprintf(v, cap, "Nrm(%s)", s0);
		break;
	case OP_CRS:
		snprintf(v, cap, "float4(Crs((%s).xyz, (%s).xyz), 0.0f)", s0,
			 s1);
		break;
	case OP_LRP:
		snprintf(v, cap,
			 nonzero_literal(c, &in->src[0]) ?
				 "%s * (%s - %s) + %s" :
				 "Mad(%s, %s - %s, %s)",
			 s0, s1, s2, s2);
		break;
	case OP_CMP:
		snprintf(v, cap, "(%s >= 0.0f ? %s : %s)", s0, s1, s2);
		break;
	case OP_CND:
		snprintf(v, cap, "(%s > 0.5f ? %s : %s)", s0, s1, s2);
		break;
	case OP_DP2ADD:
		snprintf(v, cap,
			 plain ? "(float4)(dot((%s).xy, (%s).xy) + (%s).x)" :
				 "(float4)(Dp2(%s, %s) + (%s).x)",
			 s0, s1, s2);
		break;
	case OP_DSX:
	case OP_DSY:
		if (!c->info->pixel)
			fail(c, "derivatives in a vertex shader");
		snprintf(v, cap, "%s(%s)", in->op == OP_DSX ? "ddx" : "ddy",
			 s0);
		break;
	case OP_SINCOS:
		snprintf(v, cap, "float4(cos((%s).x), sin((%s).x), 0.0f, 0.0f)",
			 s0, s0);
		break;
	case OP_LIT:
		snprintf(v, cap, "Lit(%s)", s0);
		break;
	case OP_DST:
		snprintf(v, cap,
			 "float4(1.0f, M((%s).y, (%s).y), (%s).z, (%s).w)", s0,
			 s1, s0, s1);
		break;
	case OP_M4x4:
	case OP_M4x3:
	case OP_M3x4:
	case OP_M3x3:
	case OP_M3x2:
		op_matrix(c, in, s0, v, cap);
		break;
	case OP_SETP:
		snprintf(v, cap, "(%s %s %s)", s0, cmp_op(in->ctl), s1);
		break;
	default:
		return 0;
	}
	return 1;
}

static void op_mova(struct ctx *c, const struct ins *in, const char *s0)
{
	int k;

	line(c, "{ float4 t = %s;", s0);
	for (k = 0; k < 4; ++k)
		if (in->dst.mask & (1u << k))
			line(c, "  a0.%s = (int)floor(t.%s + 0.5f);", comp(k),
			     comp(k));
	line(c, "}");
}

static void one(struct ctx *c, unsigned int idx)
{
	const struct ins *in = &c->ins[idx];
	char s[3][512] = { "", "", "" }, v[2048];
	unsigned int i;

	if (!skips_sources(in->op))
		for (i = 0; i < in->nsrc && i < 3; ++i)
			src_expr(c, &in->src[i], s[i], sizeof(s[i]));
	switch (in->op) {
	case OP_NOP:
	case OP_PHASE:
		return;
	case OP_MOVA:
		op_mova(c, in, s[0]);
		return;
	case OP_TEX:
	case OP_TEXLDL:
	case OP_TEXLDD:
		op_texld(c, in);
		return;
	case OP_TEXKILL:
		op_texkill(c, in);
		return;
	}
	if (op_flow(c, in, s[0], s[1]))
		return;
	if (op_math(c, in, s[0], s[1], s[2], v, sizeof(v)))
		store(c, in, v);
	else
		fail(c, "opcode %u is not supported", in->op);
}

static void translate_range(struct ctx *c, unsigned int from, unsigned int to)
{
	unsigned int i;

	for (i = from; i < to && !c->failed; ++i)
		one(c, i);
}

/* The main program ends at the first ret or label. */
static void translate_main(struct ctx *c)
{
	unsigned int end = c->nins, i;

	for (i = 0; i < c->nins; ++i)
		if (c->ins[i].op == OP_RET || c->ins[i].op == OP_LABEL) {
			end = i;
			break;
		}
	translate_range(c, 0, end);
}

/* --- the program -------------------------------------------------------- */

static void prelude_resources(struct ctx *c)
{
	int pixel = c->info->pixel;
	unsigned int s;

	emit(c,
	     "cbuffer %s : register(b%d)\n{\n"
	     "    float4 c[%u];\n    int4 ci[16];\n    uint4 cb[4];\n};\n",
	     pixel ? "SmPs" : "SmVs", pixel ? SM_HLSL_CB_PS : SM_HLSL_CB_VS,
	     nconst(c));
	emit(c,
	     "cbuffer SmAux : register(b%d)\n{\n"
	     "    float4 half_pixel;\n    float4 alpha_ref;\n"
	     "    float4 lod_bias[4];\n    float4 clip_plane[6];\n"
	     "    uint4 clip_on;\n    float4 rscale;\n};\n\n",
	     SM_HLSL_CB_AUX);
	for (s = 0; s < 16; ++s) {
		unsigned int type = c->info->sampler[s];
		int shadow = pixel && c->opts &&
			     (c->opts->shadow_mask >> s) & 1;

		if (!type)
			continue;
		if (!pixel && s >= 4) {
			fail(c, "vertex sampler s%u", s);
			return;
		}
		if (type == 3)
			emit(c, "TextureCube<float4> tx%u : register(t%u);\n",
			     s, s);
		else if (type == 4)
			emit(c, "Texture3D<float4> tx%u : register(t%u);\n", s,
			     s);
		else if (shadow)
			emit(c, "Texture2D<float> tx%u : register(t%u);\n", s,
			     s);
		else
			emit(c, "Texture2D<float4> tx%u : register(t%u);\n", s,
			     s);
		emit(c, "%s sm%u : register(s%u);\n",
		     shadow && type != 3 && type != 4 ?
			     "SamplerComparisonState" :
			     "SamplerState",
		     s, s);
	}
	emit(c, "\n");
}

/*
 * D3D9 drivers multiply with 0 * anything = 0, infinity and NaN included,
 * and games depend on it. M() is that multiply, Mad() M() then an add.
 * Dp2 to Dp4 zero both factors of a product with a 0 in it (Z), then use
 * the native dot. Pow is exp2(y * log2(|x|)) with the same multiply, and
 * pow(x, 0) = 1, 0^0 included. Compiling with SM_HLSL_IEEE_MUL defined
 * gives plain IEEE products instead.
 */
static const char legacy_mul[] =
	"#ifdef SM_HLSL_IEEE_MUL\n"
	"float M(float a, float b) { return a * b; }\n"
	"float3 M(float3 a, float3 b) { return a * b; }\n"
	"float4 M(float4 a, float4 b) { return a * b; }\n"
	"float4 Z(float4 a, float4 b) { return a; }\n"
	"float4 Mad(float4 a, float4 b, float4 c) { return a * b + c; }\n"
	"float Pow(float x, float y)\n{\n"
	"    return y == 0.0f ? 1.0f : pow(abs(x), y);\n}\n"
	"#else\n"
	"float M(float a, float b)\n{\n"
	"    return min(abs(a), abs(b)) == 0.0f ? 0.0f : a * b;\n}\n"
	"float3 M(float3 a, float3 b)\n{\n"
	"    return min(abs(a), abs(b)) == 0.0f ? (float3)0.0f : a * b;\n}\n"
	"float4 M(float4 a, float4 b)\n{\n"
	"    return min(abs(a), abs(b)) == 0.0f ? (float4)0.0f : a * b;\n}\n"
	"float4 Mad(float4 a, float4 b, float4 c)\n{\n"
	"    return min(abs(a), abs(b)) == 0.0f ? c : a * b + c;\n}\n"
	"float4 Z(float4 a, float4 b)\n{\n"
	"    return b == 0.0f ? (float4)0.0f : a;\n}\n"
	"float Pow(float x, float y)\n{\n"
	"    return y == 0.0f ? 1.0f : exp2(M(y, log2(abs(x))));\n}\n"
	"#endif\n"
	"float Dp2(float4 a, float4 b)\n{\n"
	"    return dot(Z(a, b).xy, Z(b, a).xy);\n}\n"
	"float Dp3(float4 a, float4 b)\n{\n"
	"    return dot(Z(a, b).xyz, Z(b, a).xyz);\n}\n"
	"float Dp4(float4 a, float4 b)\n{\n"
	"    return dot(Z(a, b), Z(b, a));\n}\n"
	"float3 Crs(float3 a, float3 b)\n{\n"
	"    return M(a.yzx, b.zxy) - M(a.zxy, b.yzx);\n}\n"
	"float4 Nrm(float4 v)\n{\n"
	"    float d = dot(v.xyz, v.xyz);\n"
	"    return d > 0.0f ? M(v, (float4)rsqrt(d)) : v;\n}\n";

static void prelude(struct ctx *c)
{
	unsigned int i;

	prelude_resources(c);
	/* D3D9 gives rcp(0) = +inf, -0 included. */
	emit(c, "float Rcp(float x)\n{\n"
		"    return x == 0.0f ? asfloat(0x7f800000u) : 1.0f / x;\n}\n");
	emit(c, "%s", legacy_mul);
	/*
	 * A pixel shader's colour output with NaN as 0. D3D9 shaders reach
	 * NaN through log(0) = -inf and the like; see sm_glsl.c. The bit test
	 * survives optimisations that fold isnan() away.
	 */
	emit(c,
	     "float4 Fin(float4 v)\n{\n"
	     "    return (asuint(v) & 0x7fffffffu) > 0x7f800000u ? (float4)0.0f : v;\n}\n");
	emit(c,
	     "float4 Lit(float4 s)\n{\n"
	     "    float4 r = float4(1.0f, 0.0f, 0.0f, 1.0f);\n"
	     "    if (s.x > 0.0f) {\n        r.y = s.x;\n"
	     "        if (s.y > 0.0f)\n"
	     "            r.z = Pow(s.y, clamp(s.w, -127.9961f, 127.9961f));\n"
	     "    }\n    return r;\n}\n");
	/* defi, defb and def override the buffers, as on the hardware */
	emit(c, "int4 I(int n)\n{\n");
	for (i = 0; i < c->nidef; ++i)
		emit(c, "    if (n == %u) return int4(%d, %d, %d, %d);\n",
		     c->idef[i].reg, c->idef[i].v[0], c->idef[i].v[1],
		     c->idef[i].v[2], c->idef[i].v[3]);
	emit(c, "    return ci[n & 15];\n}\n");
	emit(c, "bool B(int n)\n{\n");
	for (i = 0; i < c->nbdef; ++i)
		emit(c, "    if (n == %u) return %s;\n", c->bdef[i].reg,
		     c->bdef[i].v ? "true" : "false");
	emit(c, "    return cb[(n >> 2) & 3][n & 3] != 0u;\n}\n");
	emit(c, "float4 C(int n)\n{\n");
	for (i = 0; c->rel_const && i < c->nfdef; ++i) {
		char v[256];

		vec4_lit(c->fdef[i].v, v, sizeof(v));
		emit(c, "    if (n == %u) return %s;\n", c->fdef[i].reg, v);
	}
	emit(c,
	     "    if (n >= 0 && n < %u) return c[n];\n"
	     "    return (float4)0.0f;\n}\n\n",
	     nconst(c));
}

static void add_out(SmInfo *info, uint8_t usage, uint8_t index, uint8_t reg)
{
	unsigned int i;

	for (i = 0; i < info->nout; ++i)
		if (info->out[i].usage == usage && info->out[i].index == index)
			return;
	if (info->nout < 16)
		info->out[info->nout++] = decl(usage, index, reg);
}

/* A varying's slot, failing the translation for a semantic without one. */
static int varying(struct ctx *c, unsigned int usage, unsigned int index)
{
	int l = sm_hlsl_location(usage, index);

	if (l < 0)
		fail(c, "no slot for %s%u", sm_hlsl_semantic(usage), index);
	return l;
}

/* Slots 0 to last, in order: see "Varyings" in sm_hlsl.h. */
static void varying_members(struct ctx *c, int last, const uint8_t *centroid)
{
	char name[24];
	int l;

	for (l = 0; l <= last; ++l) {
		slot_semantic(l, name);
		emit(c, "    %sfloat4 l%d : %s;\n",
		     centroid && centroid[l] ? "centroid " : "", l, name);
	}
}

static void vertex_outputs(struct ctx *c)
{
	SmInfo *info = c->info;
	unsigned int r, i;

	if (info->major >= 3) {
		for (r = 0; r < 16; ++r)
			if (c->out_used[r])
				add_out(info, c->out_decl[r].usage,
					c->out_decl[r].index, (uint8_t)r);
		return;
	}
	add_out(info, SM_POSITION, 0, 0);
	for (i = 0; i < 2; ++i)
		add_out(info, SM_COLOR, (uint8_t)i, (uint8_t)i);
	for (i = 0; i < 8; ++i)
		add_out(info, SM_TEXCOORD, (uint8_t)i, (uint8_t)i);
	add_out(info, SM_FOG, 0, 0);
}

static void vertex_inputs(struct ctx *c)
{
	SmInfo *info = c->info;
	unsigned int r;

	if (!info->nin)
		return;
	emit(c, "struct SmVsIn\n{\n");
	for (r = 0; r < 16; ++r) {
		unsigned int k = c->opts ? c->opts->attr_int[r] : 0;
		const SmDecl *d = &c->in_decl[r];

		if (!c->in_used[r])
			continue;
		emit(c, "    %s v%u : %s%u;\n",
		     k == 1	      ? "int4" :
		     k == 2	      ? "uint4" :
		     k == 3 || k == 4 ? "uint" :
					"float4",
		     r, sm_hlsl_semantic(d->usage), d->index);
	}
	emit(c, "};\n\n");
}

static void vertex_unpack(struct ctx *c)
{
	unsigned int r;

	for (r = 0; r < 16; ++r) {
		unsigned int k = c->opts ? c->opts->attr_int[r] : 0;

		if (!c->in_used[r])
			continue;
		if (k == 3) /* UDEC3 */
			emit(c,
			     "    v[%u] = float4((float3)(uint3(vin.v%u, vin.v%u >> 10, vin.v%u >> 20) & 1023u), 1.0f);\n",
			     r, r, r, r);
		else if (k == 4) /* DEC3N: each signed 10 bits over 511 */
			emit(c,
			     "    v[%u] = float4(max((float3)((int3)(uint3(vin.v%u, vin.v%u >> 10, vin.v%u >> 20) << 22) >> 22) / 511.0f, -1.0f), 1.0f);\n",
			     r, r, r, r);
		else
			emit(c, "    v[%u] = (float4)vin.v%u;\n", r, r);
	}
}

/* Where each varying slot gets its value from, for the vertex shader. */
static void vertex_store(struct ctx *c)
{
	SmInfo *info = c->info;
	unsigned int r, i;
	int l;

	if (info->major < 3) {
		/* D3D9 clamps vs 1.x and 2.x colour outputs to 0..1. */
		for (i = 0; i < 2; ++i)
			emit(c, "    vout.l%d = saturate(oD[%u]);\n",
			     sm_hlsl_location(SM_COLOR, i), i);
		for (i = 0; i < 8; ++i)
			emit(c, "    vout.l%d = oT[%u];\n",
			     sm_hlsl_location(SM_TEXCOORD, i), i);
		emit(c, "    vout.l%d = (float4)oFog;\n",
		     sm_hlsl_location(SM_FOG, 0));
		emit(c, "    float4 pos = oPos;\n");
		return;
	}
	emit(c, "    float4 pos = float4(0.0f, 0.0f, 0.0f, 1.0f);\n");
	for (r = 0; r < 16; ++r) {
		const SmDecl *d = &c->out_decl[r];

		if (!c->out_used[r] || d->usage == SM_PSIZE)
			continue;
		if (d->usage == SM_POSITION && d->index == 0) {
			emit(c, "    pos = o[%u];\n", r);
			continue;
		}
		l = varying(c, d->usage, d->index);
		if (l >= 0)
			emit(c, "    vout.l%d = o[%u];\n", l, r);
	}
}

static void vertex_program(struct ctx *c)
{
	SmInfo *info = c->info;
	unsigned int r, i;
	int last;

	for (r = 0; r < 16; ++r)
		if (c->in_used[r])
			info->in[info->nin++] = c->in_decl[r];
	vertex_outputs(c);
	for (i = 0; i < info->nout; ++i)
		if (extra_slot(&info->out[i]) < 0 &&
		    !(info->out[i].usage == SM_POSITION &&
		      info->out[i].index == 0) &&
		    info->out[i].usage != SM_PSIZE)
			varying(c, info->out[i].usage, info->out[i].index);
	if (c->opts)
		for (i = 0; i < c->opts->nvs_extra; ++i)
			if (extra_slot(&c->opts->vs_extra[i]) < 0 &&
			    c->opts->vs_extra[i].usage != SM_PSIZE &&
			    !(c->opts->vs_extra[i].usage == SM_POSITION &&
			      c->opts->vs_extra[i].index == 0))
				varying(c, c->opts->vs_extra[i].usage,
					c->opts->vs_extra[i].index);
	last = sm_hlsl_last_location(info, c->opts);
	vertex_inputs(c);
	emit(c, "struct SmVsOut\n{\n    float4 pos : SV_Position;\n");
	varying_members(c, last, NULL);
	emit(c, "#ifndef SM_HLSL_NO_CLIP\n"
		"    float3 cd0 : SV_ClipDistance0;\n"
		"    float3 cd1 : SV_ClipDistance1;\n#endif\n};\n\n");
	emit(c,
	     "float Cd(float4 p, uint i)\n{\n"
	     "    return (clip_on.x & (1u << i)) != 0u ? dot(p, clip_plane[i]) : 1.0f;\n}\n\n");
	emit(c, "SmVsOut main(%s)\n{\n", info->nin ? "SmVsIn vin" : "");
	emit(c, "    SmVsOut vout = (SmVsOut)0;\n"
		"    float4 r[32] = (float4[32])0;\n"
		"    float4 v[16] = (float4[16])0;\n"
		"    float4 o[16] = (float4[16])0;\n"
		"    float4 oD[2] = (float4[2])0;\n"
		"    float4 oT[8] = (float4[8])0;\n"
		"    int4 a0 = (int4)0;\n    float4 a0f = (float4)0.0f;\n"
		"    int aL = 0;\n    bool4 p0 = (bool4)false;\n"
		"    float4 oPos = float4(0.0f, 0.0f, 0.0f, 1.0f);\n"
		"    float oFog = 0.0f, oPts = 1.0f;\n");
	vertex_unpack(c);
	translate_main(c);
	vertex_store(c);
	emit(c, "#ifndef SM_HLSL_NO_CLIP\n"
		"    vout.cd0 = float3(Cd(pos, 0), Cd(pos, 1), Cd(pos, 2));\n"
		"    vout.cd1 = float3(Cd(pos, 3), Cd(pos, 4), Cd(pos, 5));\n"
		"#endif\n");
	/* D3D9's pixel centres: the half-pixel shift D3D10 and later lack */
	emit(c, "    pos.xy += half_pixel.xy * pos.w;\n"
		"    vout.pos = pos;\n    return vout;\n}\n");
}

/* Records a pixel shader input and its slot; returns the slot or -1. */
static int pixel_input(struct ctx *c, const SmDecl *d, int centroid,
		       uint8_t *slot_centroid)
{
	int l = varying(c, d->usage, d->index);
	unsigned int i;

	if (l < 0)
		return -1;
	if (centroid)
		slot_centroid[l] = 1;
	for (i = 0; i < c->info->nin; ++i)
		if (c->info->in[i].usage == d->usage &&
		    c->info->in[i].index == d->index)
			return l;
	c->info->in[c->info->nin++] = *d;
	return l;
}

static void pixel_inputs(struct ctx *c, uint8_t *slot_centroid)
{
	SmInfo *info = c->info;
	unsigned int r;

	if (info->major >= 3) {
		for (r = 0; r < 16; ++r) {
			const SmDecl *d = &c->in_decl[r];

			if (!c->in_used[r] ||
			    (d->usage == SM_POSITION && d->index == 0))
				continue;
			pixel_input(c, d, c->in_centroid[r], slot_centroid);
		}
		return;
	}
	for (r = 0; r < 2; ++r) {
		SmDecl d = decl(SM_COLOR, r, r);

		if (c->in_used[r])
			pixel_input(c, &d, c->in_centroid[r], slot_centroid);
	}
	for (r = 0; r < 8; ++r) {
		SmDecl d = decl(SM_TEXCOORD, r, r);

		if (c->tex_used[r])
			pixel_input(c, &d, c->tex_centroid[r], slot_centroid);
	}
}

static void pixel_load(struct ctx *c)
{
	SmInfo *info = c->info;
	unsigned int r;

	for (r = 0; r < 16 && info->major >= 3; ++r) {
		const SmDecl *d = &c->in_decl[r];

		if (!c->in_used[r])
			continue;
		if (d->usage == SM_POSITION && d->index == 0)
			emit(c, "    v[%u] = pin.pos;\n", r);
		else if (sm_hlsl_location(d->usage, d->index) >= 0)
			emit(c, "    v[%u] = pin.l%d;\n", r,
			     sm_hlsl_location(d->usage, d->index));
	}
	for (r = 0; r < 2 && info->major < 3; ++r)
		if (c->in_used[r])
			emit(c, "    v[%u] = pin.l%d;\n", r,
			     sm_hlsl_location(SM_COLOR, r));
	for (r = 0; r < 8 && info->major < 3; ++r)
		if (c->tex_used[r])
			emit(c, "    tc[%u] = pin.l%d;\n", r,
			     sm_hlsl_location(SM_TEXCOORD, r));
}

/* The alpha test: the fixed-function stage D3D9 runs after a pixel shader. */
static void alpha_test(struct ctx *c)
{
	static const char *const ops[] = { "",	 "",  "<",  "==",
					   "<=", ">", "!=", ">=" };
	unsigned int f = c->opts ? c->opts->alpha_func : 0;

	if (f == 1) /* NEVER */
		emit(c, "    discard;\n");
	else if (f > 1 && f < 8)
		emit(c,
		     "    if (!(oC[0].w %s alpha_ref.x))\n        discard;\n",
		     ops[f]);
}

static void pixel_program(struct ctx *c)
{
	SmInfo *info = c->info;
	uint8_t slot_centroid[SM_HLSL_VARYINGS] = { 0 };
	int depth_out = info->writes_depth &&
			!(c->opts && c->opts->no_depth_out);
	unsigned int outs = info->color_outputs ? info->color_outputs : 1;
	unsigned int i;

	pixel_inputs(c, slot_centroid);
	emit(c, "struct SmPsIn\n{\n    float4 pos : SV_Position;\n");
	varying_members(c, sm_hlsl_last_location(info, NULL), slot_centroid);
	emit(c, "};\n\nstruct SmPsOut\n{\n");
	for (i = 0; i < 4; ++i)
		if (outs & (1u << i))
			emit(c, "    float4 c%u : SV_Target%u;\n", i, i);
	if (depth_out)
		emit(c, "    float depth : SV_Depth;\n");
	emit(c, "};\n\n");
	emit(c, "SmPsOut main(SmPsIn pin%s)\n{\n",
	     c->vface ? ", bool face : SV_IsFrontFace" : "");
	emit(c, "    SmPsOut pout;\n"
		"    float4 r[32] = (float4[32])0;\n"
		"    float4 v[16] = (float4[16])0;\n"
		"    float4 tc[8] = (float4[8])0;\n"
		"    float4 oC[4] = (float4[4])0;\n"
		"    float oDepth = pin.pos.z;\n"
		"    int aL = 0;\n    bool4 p0 = (bool4)false;\n"
		"    int4 a0 = (int4)0;\n");
	if (c->vpos)
		emit(c,
		     "    float4 vpos = float4(pin.pos.xy * rscale.xy - 0.5f, 0.0f, 0.0f);\n");
	if (c->vface)
		emit(c, "    float4 vface = (float4)(face ? 1.0f : -1.0f);\n");
	pixel_load(c);
	translate_main(c);
	alpha_test(c);
	for (i = 0; i < 4; ++i)
		if (outs & (1u << i))
			emit(c, "    pout.c%u = Fin(oC[%u]);\n", i, i);
	if (depth_out)
		emit(c, "    pout.depth = oDepth;\n");
	emit(c, "    return pout;\n}\n");
}

static struct ins g_ins_pool[MAX_INS];

int sm_hlsl_info(const uint32_t *tokens, size_t ntokens, SmInfo *info)
{
	static char scratch[1 << 18];

	return sm_hlsl_translate(tokens, ntokens, NULL, info, scratch,
				 sizeof(scratch), NULL, 0) != 0;
}

size_t sm_hlsl_translate(const uint32_t *tokens, size_t ntokens,
			 const SmOpts *opts, SmInfo *info, char *out,
			 size_t cap, char *err, size_t errcap)
{
	/* large: callers serialise translations */
	static struct ctx ctx;
	struct ctx *c = &ctx;

	memset(c, 0, sizeof(*c));
	memset(info, 0, sizeof(*info));
	c->info = info;
	c->opts = opts;
	c->ins = g_ins_pool;
	c->out = out;
	c->cap = cap;
	c->err = err;
	c->errcap = errcap;
	if (err && errcap)
		err[0] = 0;
	if (!ntokens) {
		fail(c, "no tokens");
		return 0;
	}
	if (!parse(c, tokens, ntokens) || !cap)
		return 0;
	prelude(c);
	if (info->pixel)
		pixel_program(c);
	else
		vertex_program(c);
	if (c->overflow)
		fail(c, "output buffer too small");
	if (c->loops != 0 || c->depth != 0)
		fail(c, "unbalanced flow control");
	return c->failed ? 0 : c->len;
}
