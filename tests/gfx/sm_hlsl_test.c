/*
 * Runs the HLSL shader translator (runtime/portable/gfx/sm_hlsl.c) over a
 * folder of D3D9 shaders and compiles every result with D3DCompile, as the
 * Direct3D 11 and 12 back ends do at run time (vs_5_0 / ps_5_0,
 * optimisation level 3). Windows only; tools/sm_hlsl_test.sh builds it.
 *
 *   build/sm_hlsl_test <folder> <out folder> [--opts] [--jobs n] [--save]
 *                      [--warnings] [--cost]
 *
 * Every vertex shader is compiled twice, the second time with
 * SM_HLSL_NO_CLIP. --opts also compiles the options a draw can ask for:
 *   - pixel: alpha test, every 2D sampler compared (shadow), no depth out;
 *     alpha NEVER with every 2D sampler read as depth; and every sampler
 *     with missing channels read as 1 (tex_one);
 *   - vertex: every input as an integer kind in turn, and extra varyings.
 *
 * Then the interface, through D3DReflect:
 *   - the constant buffers have the sizes and offsets sm_hlsl.h states;
 *   - vertex and pixel shaders link as D3D11 links them. Each pixel shader
 *     is paired with a few vertex shaders. The vertex shader is translated
 *     again with vs_extra as a back end does, and every pixel input must
 *     be a vertex output with the same semantic and register.
 *
 * The HLSL of every failure goes to the output folder, of every shader with
 * --save. --warnings prints the compiler's warnings. --cost compares the
 * instruction counts with the legacy multiply and with SM_HLSL_IEEE_MUL.
 * Prints the failures, then the counts.
 */
#define COBJMACROS
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3dcompiler.h>
#include <d3d11shader.h>
#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sm_hlsl.h"

#define ARRAY_SIZE(a) (sizeof(a) / sizeof((a)[0]))

#define MAX_SHADERS 8192
#define MAX_SIG 40

/* One element of a signature: semantic, index, register, mask. */
struct sig {
	char name[24];
	unsigned int index, reg, mask, sysval;
};

struct shader {
	char name[128];
	uint32_t *tok;
	size_t nt;
	SmInfo info;
	int ok;
	struct sig out[MAX_SIG]; /* vertex outputs, or pixel inputs */
	unsigned int nsig;
};

static struct shader g_sh[MAX_SHADERS];
static unsigned int g_nsh;
static const char *g_outdir;
static CRITICAL_SECTION g_lock; /* the translator and the counters */
static LONG g_next;
static unsigned int g_compiled, g_failed, g_warned;
static int g_opts, g_save, g_warnings, g_cost;
/* instructions with the legacy multiply and with SM_HLSL_IEEE_MUL */
static unsigned long long g_ins_legacy, g_ins_ieee;

static const GUID iid_reflect = { 0x8d536ca1,
				  0x0cca,
				  0x4956,
				  { 0xa8, 0x37, 0x78, 0x69, 0x63, 0x75, 0x55,
				    0x84 } };

static SmDecl decl(unsigned int usage, unsigned int index, unsigned int reg)
{
	SmDecl d = { (uint8_t)usage, (uint8_t)index, (uint8_t)reg, 1 };

	return d;
}

static void save(const char *name, const char *variant, const char *src)
{
	char path[1024];
	FILE *f;

	snprintf(path, sizeof(path), "%s/%s%s.hlsl", g_outdir, name, variant);
	f = fopen(path, "w");
	if (!f)
		return;
	fputs(src, f);
	fclose(f);
}

/* Translates under the lock; returns a malloc'd source or NULL. */
static char *translate(const struct shader *s, const SmOpts *o, SmInfo *info,
		       char *err, size_t errcap)
{
	static char buf[1 << 20];
	char *src = NULL;
	size_t n;

	EnterCriticalSection(&g_lock);
	n = sm_hlsl_translate(s->tok, s->nt, o, info, buf, sizeof(buf), err,
			      errcap);
	if (n) {
		src = malloc(n + 1);
		memcpy(src, buf, n + 1);
	}
	LeaveCriticalSection(&g_lock);
	return src;
}

/* define: 0 none, 1 SM_HLSL_NO_CLIP, 2 SM_HLSL_IEEE_MUL */
static ID3DBlob *compile(const char *src, int pixel, int define, ID3DBlob **log)
{
	static const D3D_SHADER_MACRO defs[2][2] = {
		{ { "SM_HLSL_NO_CLIP", "1" }, { NULL, NULL } },
		{ { "SM_HLSL_IEEE_MUL", "1" }, { NULL, NULL } },
	};
	ID3DBlob *code = NULL;
	HRESULT hr;

	*log = NULL;
	hr = D3DCompile(src, strlen(src), NULL,
			define ? defs[define - 1] : NULL, NULL, SM_HLSL_ENTRY,
			pixel ? "ps_5_0" : "vs_5_0",
			D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &code, log);
	if (FAILED(hr)) {
		if (code)
			ID3D10Blob_Release(code);
		return NULL;
	}
	return code;
}

static void count(int ok, int warned)
{
	EnterCriticalSection(&g_lock);
	if (ok)
		g_compiled++;
	else
		g_failed++;
	if (warned)
		g_warned++;
	LeaveCriticalSection(&g_lock);
}

static unsigned int instructions(ID3DBlob *code)
{
	ID3D11ShaderReflection *r = NULL;
	D3D11_SHADER_DESC d;

	if (FAILED(D3DReflect(ID3D10Blob_GetBufferPointer(code),
			      ID3D10Blob_GetBufferSize(code), &iid_reflect,
			      (void **)&r)))
		return 0;
	r->lpVtbl->GetDesc(r, &d);
	r->lpVtbl->Release(r);
	return d.InstructionCount;
}

/* Adds the instruction counts with and without the legacy multiply. */
static void cost(const char *src, int pixel, ID3DBlob *code)
{
	ID3DBlob *log, *ieee = compile(src, pixel, 2, &log);

	if (log)
		ID3D10Blob_Release(log);
	if (!ieee)
		return;
	EnterCriticalSection(&g_lock);
	g_ins_legacy += instructions(code);
	g_ins_ieee += instructions(ieee);
	LeaveCriticalSection(&g_lock);
	ID3D10Blob_Release(ieee);
}

/* Reads a signature (outputs of a vertex shader, inputs of a pixel one). */
static void read_sig(ID3DBlob *code, int pixel, struct shader *s)
{
	ID3D11ShaderReflection *r = NULL;
	D3D11_SHADER_DESC d;
	unsigned int i, n;

	s->nsig = 0;
	if (FAILED(D3DReflect(ID3D10Blob_GetBufferPointer(code),
			      ID3D10Blob_GetBufferSize(code), &iid_reflect,
			      (void **)&r)))
		return;
	r->lpVtbl->GetDesc(r, &d);
	n = pixel ? d.InputParameters : d.OutputParameters;
	for (i = 0; i < n && s->nsig < MAX_SIG; ++i) {
		D3D11_SIGNATURE_PARAMETER_DESC p;
		struct sig *g = &s->out[s->nsig++];

		if (pixel)
			r->lpVtbl->GetInputParameterDesc(r, i, &p);
		else
			r->lpVtbl->GetOutputParameterDesc(r, i, &p);
		snprintf(g->name, sizeof(g->name), "%s", p.SemanticName);
		g->index = p.SemanticIndex;
		g->reg = p.Register;
		g->mask = pixel ? p.ReadWriteMask : p.Mask;
		g->sysval = p.SystemValueType;
	}
	r->lpVtbl->Release(r);
}

/* The constant buffer layout sm_hlsl.h promises. Returns 0 on a mismatch. */
static int check_cbuffers(ID3DBlob *code, const char *name)
{
	static const struct {
		const char *cb, *var;
		unsigned int offset, size;
	} want[] = {
		{ "SmVs", "c", 0, 4096 },
		{ "SmVs", "ci", 4096, 256 },
		{ "SmVs", "cb", 4352, 64 },
		{ "SmPs", "c", 0, 3584 },
		{ "SmPs", "ci", 3584, 256 },
		{ "SmPs", "cb", 3840, 64 },
		{ "SmAux", "half_pixel", 0, 16 },
		{ "SmAux", "alpha_ref", 16, 16 },
		{ "SmAux", "lod_bias", 32, 64 },
		{ "SmAux", "clip_plane", 96, 96 },
		{ "SmAux", "clip_on", 192, 16 },
		{ "SmAux", "rscale", 208, 16 },
	};
	static const struct {
		const char *cb;
		unsigned int size;
	} sizes[] = { { "SmVs", 4416 }, { "SmPs", 3904 }, { "SmAux", 224 } };
	ID3D11ShaderReflection *r = NULL;
	int good = 1;
	unsigned int i;

	if (FAILED(D3DReflect(ID3D10Blob_GetBufferPointer(code),
			      ID3D10Blob_GetBufferSize(code), &iid_reflect,
			      (void **)&r)))
		return 0;
	for (i = 0; i < ARRAY_SIZE(sizes); ++i) {
		ID3D11ShaderReflectionConstantBuffer *cb;
		D3D11_SHADER_BUFFER_DESC bd;

		cb = r->lpVtbl->GetConstantBufferByName(r, sizes[i].cb);
		if (FAILED(cb->lpVtbl->GetDesc(cb, &bd)))
			continue; /* not in this stage */
		if (bd.Size != sizes[i].size) {
			printf("FAIL %s: cbuffer %s is %u bytes, not %u\n",
			       name, sizes[i].cb, bd.Size, sizes[i].size);
			good = 0;
		}
	}
	for (i = 0; i < ARRAY_SIZE(want); ++i) {
		ID3D11ShaderReflectionConstantBuffer *cb;
		ID3D11ShaderReflectionVariable *v;
		D3D11_SHADER_BUFFER_DESC bd;
		D3D11_SHADER_VARIABLE_DESC vd;

		cb = r->lpVtbl->GetConstantBufferByName(r, want[i].cb);
		if (FAILED(cb->lpVtbl->GetDesc(cb, &bd)))
			continue;
		v = cb->lpVtbl->GetVariableByName(cb, want[i].var);
		if (FAILED(v->lpVtbl->GetDesc(v, &vd)) ||
		    vd.StartOffset != want[i].offset ||
		    vd.Size != want[i].size) {
			printf("FAIL %s: %s.%s is not at %u, %u bytes\n", name,
			       want[i].cb, want[i].var, want[i].offset,
			       want[i].size);
			good = 0;
		}
	}
	r->lpVtbl->Release(r);
	return good;
}

/*
 * Translates and compiles one variant. sig, if set, receives the
 * signature and the cbuffer check runs. Returns 1 when it compiled.
 */
static int build(struct shader *s, const SmOpts *o, const char *variant,
		 struct shader *sig)
{
	char err[256];
	SmInfo info;
	char *src = translate(s, o, &info, err, sizeof(err));
	int pass, good = 1;

	if (!src) {
		printf("FAIL %s%s: translation: %s\n", s->name, variant, err);
		count(0, 0);
		return 0;
	}
	for (pass = 0; pass < (info.pixel ? 1 : 2); ++pass) {
		ID3DBlob *log, *code = compile(src, info.pixel, pass, &log);
		const char *text = log ? ID3D10Blob_GetBufferPointer(log) : "";

		if (!code) {
			printf("FAIL %s%s%s: %.600s\n", s->name, variant,
			       pass ? " (SM_HLSL_NO_CLIP)" : "", text);
			save(s->name, variant, src);
			good = 0;
		} else if (g_warnings && log && strstr(text, "warning")) {
			printf("WARN %s%s: %.600s\n", s->name, variant, text);
		}
		if (code && g_save && !pass)
			save(s->name, variant, src);
		if (code && sig && !pass) {
			read_sig(code, info.pixel, sig);
			if (!check_cbuffers(code, s->name))
				good = 0;
			if (g_cost)
				cost(src, info.pixel, code);
		}
		count(code != NULL, log && strstr(text, "warning"));
		if (log)
			ID3D10Blob_Release(log);
		if (code)
			ID3D10Blob_Release(code);
	}
	free(src);
	return good;
}

static void build_variants(struct shader *s)
{
	SmOpts o;
	unsigned int i;

	memset(&o, 0, sizeof(o));
	if (s->info.pixel) {
		o.alpha_func = 5;
		for (i = 0; i < 16; ++i)
			if (s->info.sampler[i] == 2)
				o.shadow_mask |= (uint16_t)(1u << i);
		o.no_depth_out = 1;
		s->ok &= build(s, &o, ".opt", NULL);
		memset(&o, 0, sizeof(o));
		o.alpha_func = 1;
		for (i = 0; i < 16; ++i)
			if (s->info.sampler[i] == 2)
				o.depth_mask |= (uint16_t)(1u << i);
		s->ok &= build(s, &o, ".opt2", NULL);
		memset(&o, 0, sizeof(o));
		o.alpha_func = 7;
		for (i = 0; i < 16; ++i)
			o.tex_one[i] = (uint8_t)(i & 1 ? 0xE : 0xC);
		s->ok &= build(s, &o, ".opt3", NULL);
		return;
	}
	for (i = 0; i < 16; ++i)
		o.attr_int[i] = (uint8_t)(1 + i % 4);
	o.vs_extra[o.nvs_extra++] = decl(SM_TEXCOORD, 9, 0);
	o.vs_extra[o.nvs_extra++] = decl(SM_COLOR, 1, 0);
	s->ok &= build(s, &o, ".opt", NULL);
}

static DWORD WINAPI worker(void *arg)
{
	LONG i;

	(void)arg;
	while ((i = InterlockedIncrement(&g_next) - 1) < (LONG)g_nsh) {
		struct shader *s = &g_sh[i];
		char err[256];

		EnterCriticalSection(&g_lock);
		s->ok = sm_hlsl_info(s->tok, s->nt, &s->info);
		LeaveCriticalSection(&g_lock);
		if (!s->ok) {
			translate(s, NULL, &s->info, err, sizeof(err));
			printf("FAIL %s: translation: %s\n", s->name, err);
			count(0, 0);
			continue;
		}
		s->ok = build(s, NULL, "", s);
		if (s->ok && g_opts)
			build_variants(s);
	}
	return 0;
}

static void run(unsigned int jobs)
{
	HANDLE th[16];
	unsigned int i;

	g_next = 0;
	for (i = 0; i < jobs; ++i)
		th[i] = CreateThread(NULL, 1 << 22, worker, NULL, 0, NULL);
	WaitForMultipleObjects(jobs, th, TRUE, INFINITE);
	for (i = 0; i < jobs; ++i)
		CloseHandle(th[i]);
}

/* What the pixel shader reads that the vertex shader does not write. */
static void link_extra(const SmInfo *vs, const SmInfo *ps, SmOpts *o)
{
	unsigned int i, k;

	memset(o, 0, sizeof(*o));
	for (i = 0; i < ps->nin; ++i) {
		int found = 0;

		for (k = 0; k < vs->nout; ++k)
			if (vs->out[k].usage == ps->in[i].usage &&
			    vs->out[k].index == ps->in[i].index)
				found = 1;
		if (!found && o->nvs_extra < 16)
			o->vs_extra[o->nvs_extra++] = ps->in[i];
	}
}

/*
 * D3D11's rule: each pixel input is a vertex output at the same register,
 * with the components the pixel shader reads written.
 */
static int linked(const struct shader *vs, const struct shader *ps)
{
	unsigned int i, k;

	for (i = 0; i < ps->nsig; ++i) {
		const struct sig *p = &ps->out[i];
		int found = 0;

		if (p->sysval == D3D_NAME_IS_FRONT_FACE)
			continue;
		for (k = 0; k < vs->nsig; ++k) {
			const struct sig *v = &vs->out[k];

			if (!_stricmp(v->name, p->name) &&
			    v->index == p->index) {
				found = v->reg == p->reg &&
					(p->mask & ~v->mask) == 0;
				break;
			}
		}
		if (!found) {
			printf("FAIL link %s -> %s: %s%u (v%u)\n", vs->name,
			       ps->name, p->name, p->index, p->reg);
			return 0;
		}
	}
	return 1;
}

static void check_links(unsigned int per_ps)
{
	unsigned int vs[MAX_SHADERS], nvs = 0, i, k, pairs = 0, bad = 0;
	unsigned int extra = 0;

	for (i = 0; i < g_nsh; ++i)
		if (g_sh[i].ok && !g_sh[i].info.pixel)
			vs[nvs++] = i;
	if (!nvs)
		return;
	for (i = 0; i < g_nsh; ++i) {
		struct shader *ps = &g_sh[i];

		if (!ps->ok || !ps->info.pixel)
			continue;
		for (k = 0; k < per_ps; ++k) {
			struct shader *v = &g_sh[vs[(i * 7 + k * 131) % nvs]];
			struct shader tmp = *v;
			SmOpts o;

			link_extra(&v->info, &ps->info, &o);
			if (o.nvs_extra) {
				extra++;
				if (!build(&tmp, &o, ".link", &tmp)) {
					bad++;
					continue;
				}
			}
			pairs++;
			if (!linked(&tmp, ps))
				bad++;
		}
	}
	printf("linked %u pairs (%u with vs_extra), failed %u\n", pairs, extra,
	       bad);
	if (bad)
		g_failed += bad;
}

static void load(const char *dir)
{
	DIR *d = opendir(dir);
	struct dirent *e;

	if (!d) {
		perror(dir);
		exit(2);
	}
	while ((e = readdir(d)) && g_nsh < MAX_SHADERS) {
		size_t n = strlen(e->d_name);
		struct shader *s = &g_sh[g_nsh];
		char path[1024];
		long len;
		FILE *f;

		if (n < 4 || strcmp(e->d_name + n - 4, ".bin"))
			continue;
		snprintf(path, sizeof(path), "%s/%s", dir, e->d_name);
		f = fopen(path, "rb");
		if (!f)
			continue;
		fseek(f, 0, SEEK_END);
		len = ftell(f);
		fseek(f, 0, SEEK_SET);
		s->tok = malloc((size_t)len + 4);
		s->nt = fread(s->tok, 4, (size_t)len / 4, f);
		fclose(f);
		snprintf(s->name, sizeof(s->name), "%s", e->d_name);
		*strrchr(s->name, '.') = 0;
		g_nsh++;
	}
	closedir(d);
}

int main(int argc, char **argv)
{
	unsigned int jobs = 3, nvs = 0, nps = 0, bad = 0, i;
	int a;

	if (argc < 3) {
		fprintf(stderr,
			"usage: %s <folder> <out> [--opts] [--jobs n] [--save] [--warnings] [--cost]\n",
			argv[0]);
		return 2;
	}
	for (a = 3; a < argc; ++a) {
		if (!strcmp(argv[a], "--opts"))
			g_opts = 1;
		else if (!strcmp(argv[a], "--cost"))
			g_cost = 1;
		else if (!strcmp(argv[a], "--save"))
			g_save = 1;
		else if (!strcmp(argv[a], "--warnings"))
			g_warnings = 1;
		else if (!strcmp(argv[a], "--jobs") && a + 1 < argc)
			jobs = (unsigned int)atoi(argv[++a]);
	}
	if (jobs < 1 || jobs > 16)
		jobs = 3;
	SetPriorityClass(GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS);
	setvbuf(stdout, NULL, _IOLBF, 1 << 16);
	InitializeCriticalSection(&g_lock);
	g_outdir = argv[2];
	CreateDirectoryA(g_outdir, NULL);
	load(argv[1]);
	run(jobs);
	for (i = 0; i < g_nsh; ++i) {
		if (!g_sh[i].ok)
			bad++;
		else if (g_sh[i].info.pixel)
			nps++;
		else
			nvs++;
	}
	printf("shaders %u (%u vertex, %u pixel passed), failed %u\n", g_nsh,
	       nvs, nps, bad);
	printf("compiles %u, failed %u, with warnings %u\n", g_compiled,
	       g_failed, g_warned);
	if (g_cost && g_ins_ieee)
		printf("instructions %llu, %llu with SM_HLSL_IEEE_MUL (+%.1f%%)\n",
		       g_ins_legacy, g_ins_ieee,
		       100.0 * ((double)g_ins_legacy / (double)g_ins_ieee - 1));
	check_links(3);
	return g_failed || bad ? 1 : 0;
}
