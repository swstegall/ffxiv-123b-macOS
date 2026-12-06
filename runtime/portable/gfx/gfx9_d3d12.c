/*
 * The Direct3D 9 back end on Direct3D 12 (gfx9.h), for Windows. It draws
 * what gfx9_d3d11.c draws: the same shaders (sm_hlsl.c), the same format
 * and state tables (gfx9_dxgi.h) and the same rules for multisampling,
 * alpha to coverage and StretchRect. Only the way work reaches the GPU
 * differs.
 *
 * One command list records everything and goes to the GPU at present, or
 * sooner when the game waits for results (g9_finish, g9_tex_read). Up to
 * three frames are in flight. Each frame owns a command allocator, the
 * upload memory it used (constants, client vertices and indices, texture
 * and buffer data) and the objects released while it was recorded. All of
 * it is reused or freed once the GPU is past the frame.
 *
 * Every draw uses one root signature: the three constant buffers as root
 * descriptors, then a texture table and a sampler table per stage.
 * Pipeline state objects are cached by everything they hold. Texture
 * tables are copied into a shader-visible heap, per frame, when they
 * change. Sampler tables are kept for as long as their heap has room.
 * Resource states are tracked per resource, and barriers wait for the
 * next command that needs them.
 *
 * Settings are gfx9_d3d11.c's: XIV_D3D_DEBUG, XIV_D3D_PROF, XIV_D3D_CACHE,
 * XIV_D3D_DUMP, XIV_D3D_SYNC and XIV_VSYNC. Both back ends compile the same
 * shaders, so they share the shader cache.
 */
#define COBJMACROS
#define CINTERFACE
#define WIDL_C_INLINE_WRAPPERS
#include <windows.h>
#include <initguid.h>
#include <d3d12.h>
#include <d3d12sdklayers.h>
#include <d3dcompiler.h>
#include <dxgi1_6.h>
#include <limits.h>
#include <math.h>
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

#define NF 3 /* frames in flight */
#define NBUF 3 /* swap chain buffers */
#define UP_PAGE (16ull << 20)
#define UP_POOL 8
#define FLUSH_UPLOAD (256ull << 20)
#define SRV_SEG 131072 /* texture descriptors per frame */
#define SAMP_HEAP 2048
#define UTIL_SAMP 2 /* point and linear tables, at the heap's start */
#define GUARD 16 /* a table's range may reach this far past what it uses */

#define SRV_STATE                                   \
	(D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | \
	 D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)
#define VB_STATE                                         \
	(D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER | \
	 D3D12_RESOURCE_STATE_INDEX_BUFFER)
#define ALL_SUB D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES

enum { RP_CB_VS, RP_CB_PS, RP_CB_AUX, RP_PS_SRV, RP_PS_SAMP, RP_VS_SRV,
       RP_VS_SAMP, RP_N };

static ID3D12Device *g_dev;
static ID3D12CommandQueue *g_queue;
static ID3D12GraphicsCommandList *g_list;
static ID3D12Fence *g_fence;
static HANDLE g_fence_ev, g_wait_obj;
static UINT64 g_fence_val;
static ID3D12RootSignature *g_root;
static IDXGISwapChain3 *g_swap;
static DxPace g_pace;
static ID3D12Resource *g_sbuf[NBUF];
static uint32_t g_srtv[NBUF];
static UINT g_swap_flags;
static HWND g_hwnd;
static SDL_Window *g_win;
static int g_vsync, g_tearing, g_debug, g_prof;
static uint32_t g_swap_w, g_swap_h;
static ID3D12InfoQueue *g_info;

/*
 * XIV_D3D_PROF: the time spent in each kind of call, per frame. A scope
 * timer, so early returns count too.
 */
enum { P_DRAW, P_SHADER, P_TEX_UP, P_BUF_UP, P_READ, P_FINISH, P_CLEAR,
       P_STRETCH, P_TARGETS, P_PRESENT, P_PSO, P_PSO_LOAD, P_BUF_NEW,
       P_TEX_NEW, P_FREE, P_N };
static const char *const g_pname[P_N] = {
	"draw",	 "shader",  "tex up",  "buf up",  "read", "finish",
	"clear", "stretch", "targets", "present", "pso", "pso load",
	"buf new", "tex new", "free"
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

/* A hash eight bytes at a time, for the larger cache keys. */
static uint64_t hash_words(const void *p, size_t n)
{
	const uint8_t *b = p;
	uint64_t h = 0x9e3779b97f4a7c15ull ^ n, w;
	size_t i = 0;

	for (; i + 8 <= n; i += 8) {
		memcpy(&w, b + i, 8);
		h = (h ^ w) * 0xff51afd7ed558ccdull;
		h ^= h >> 29;
	}
	for (; i < n; ++i)
		h = (h ^ b[i]) * 0x100000001b3ull;
	return h ^ (h >> 32);
}

static void log_debug_messages(void)
{
	if (!g_info)
		return;
	UINT64 n = ID3D12InfoQueue_GetNumStoredMessages(g_info);

	for (UINT64 i = 0; i < n && i < 32; ++i) {
		SIZE_T len = 0;

		ID3D12InfoQueue_GetMessage(g_info, i, NULL, &len);
		D3D12_MESSAGE *m = malloc(len);

		if (m && SUCCEEDED(ID3D12InfoQueue_GetMessage(g_info, i, m,
							      &len)))
			rt_log("[d3d12] %.*s\n", (int)m->DescriptionByteLength,
			       m->pDescription);
		free(m);
	}
	ID3D12InfoQueue_ClearStoredMessages(g_info);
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
	uint64_t h = hash_words(key, klen) | 1;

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

static void cache_place(Cache *c, const CEnt *ent)
{
	if (2 * (c->n + 1) > c->cap) {
		Cache o = *c;

		c->cap = o.cap ? 2 * o.cap : 256;
		c->e = calloc(c->cap, sizeof(*c->e));
		c->n = 0;
		for (uint32_t i = 0; i < o.cap; ++i)
			if (o.e[i].h)
				cache_place(c, &o.e[i]);
		free(o.e);
	}
	uint32_t i = (uint32_t)ent->h & (c->cap - 1);

	while (c->e[i].h)
		i = (i + 1) & (c->cap - 1);
	c->e[i] = *ent;
	c->n++;
}

static void cache_put(Cache *c, const void *key, uint32_t klen, uint64_t h,
		      void *val)
{
	CEnt e = { h, malloc(klen), klen, val };

	memcpy(e.key, key, klen);
	cache_place(c, &e);
}

static void cache_clear(Cache *c)
{
	for (uint32_t i = 0; i < c->cap; ++i)
		free(c->e[i].key);
	free(c->e);
	memset(c, 0, sizeof(*c));
}

/* --- descriptors the CPU keeps: views and samplers, copied when used ---- */
#define POOL_CHUNK 1024
#define POOL_HEAPS 256

typedef struct DescPool {
	D3D12_DESCRIPTOR_HEAP_TYPE type;
	UINT inc;
	ID3D12DescriptorHeap *heap[POOL_HEAPS];
	D3D12_CPU_DESCRIPTOR_HANDLE base[POOL_HEAPS];
	uint32_t nheap, next, *free, nfree, cap;
} DescPool;

static DescPool g_srvp, g_rtvp, g_dsvp, g_sampp;

static ID3D12DescriptorHeap *heap_new(D3D12_DESCRIPTOR_HEAP_TYPE type,
				      UINT n, int visible)
{
	D3D12_DESCRIPTOR_HEAP_DESC d = { type, n, 0, 0 };
	ID3D12DescriptorHeap *h = NULL;

	if (visible)
		d.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
	if (FAILED(ID3D12Device_CreateDescriptorHeap(
		    g_dev, &d, &IID_ID3D12DescriptorHeap, (void **)&h)))
		return NULL;
	return h;
}

static D3D12_CPU_DESCRIPTOR_HANDLE heap_cpu(ID3D12DescriptorHeap *h)
{
	return ID3D12DescriptorHeap_GetCPUDescriptorHandleForHeapStart(h);
}

static D3D12_GPU_DESCRIPTOR_HANDLE heap_gpu(ID3D12DescriptorHeap *h)
{
	return ID3D12DescriptorHeap_GetGPUDescriptorHandleForHeapStart(h);
}

static void pool_init(DescPool *p, D3D12_DESCRIPTOR_HEAP_TYPE type)
{
	memset(p, 0, sizeof(*p));
	p->type = type;
	p->inc = ID3D12Device_GetDescriptorHandleIncrementSize(g_dev, type);
}

/* A descriptor's id (from 1), or 0 when out of them. */
static uint32_t desc_new(DescPool *p)
{
	if (p->nfree)
		return p->free[--p->nfree];
	if (p->next == p->nheap * POOL_CHUNK) {
		if (p->nheap == POOL_HEAPS ||
		    !(p->heap[p->nheap] = heap_new(p->type, POOL_CHUNK, 0)))
			return 0;
		p->base[p->nheap] = heap_cpu(p->heap[p->nheap]);
		p->nheap++;
	}
	return ++p->next;
}

static D3D12_CPU_DESCRIPTOR_HANDLE desc_cpu(const DescPool *p, uint32_t id)
{
	D3D12_CPU_DESCRIPTOR_HANDLE h = p->base[(id - 1) / POOL_CHUNK];

	h.ptr += (SIZE_T)((id - 1) % POOL_CHUNK) * p->inc;
	return h;
}

static void desc_free(DescPool *p, uint32_t id)
{
	if (!id)
		return;
	if (p->nfree == p->cap) {
		p->cap = p->cap ? 2 * p->cap : 256;
		p->free = realloc(p->free, p->cap * sizeof(*p->free));
	}
	p->free[p->nfree++] = id;
}

/* --- frames: allocators, upload memory, objects to release later -------- */
typedef struct Page {
	ID3D12Resource *res;
	uint8_t *cpu;
	D3D12_GPU_VIRTUAL_ADDRESS gpu;
	uint64_t size, used;
	struct Page *next;
} Page;

typedef struct Frame {
	ID3D12CommandAllocator *alloc;
	UINT64 fence;
	Page *pages; /* the first is the one being filled */
	IUnknown **dead;
	uint32_t ndead, cap_dead;
	int timed; /* 1: its first GPU timestamp is written, 2: both */
} Frame;

static Frame g_fr[NF];
static uint32_t g_fi; /* the frame being recorded */
static Page *g_free_pages;
static uint32_t g_npool;
static uint64_t g_frame_upload;
static uint64_t g_serial = 1; /* counts command lists */
static uint32_t g_gen = 1; /* buffers fall back to COMMON with each list */

/* the shader-visible heaps */
static ID3D12DescriptorHeap *g_vis_srv, *g_vis_samp;
static D3D12_CPU_DESCRIPTOR_HANDLE g_vis_srv_cpu, g_vis_samp_cpu;
static D3D12_GPU_DESCRIPTOR_HANDLE g_vis_srv_gpu, g_vis_samp_gpu;
static uint32_t g_srv_head, g_samp_head;

static D3D12_RESOURCE_DESC buffer_desc(uint64_t size)
{
	D3D12_RESOURCE_DESC d;

	memset(&d, 0, sizeof(d));
	d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
	d.Width = size;
	d.Height = 1;
	d.DepthOrArraySize = 1;
	d.MipLevels = 1;
	d.SampleDesc.Count = 1;
	d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
	return d;
}

static void defer_release(void *obj);

static HRESULT create_committed(const D3D12_HEAP_PROPERTIES *hp,
				const D3D12_RESOURCE_DESC *d,
				D3D12_RESOURCE_STATES st,
				ID3D12Resource **out)
{
	return ID3D12Device_CreateCommittedResource(g_dev, hp,
						    D3D12_HEAP_FLAG_NONE, d, st,
						    NULL, &IID_ID3D12Resource,
						    (void **)out);
}

/*
 * Spare buffers and textures. The game makes a few and drops many every
 * frame as it streams the world in, and a new committed resource costs
 * about half a millisecond. A dropped one is kept once the GPU is done with
 * its frame, and handed to the next create with the same description.
 * The oldest go first past g_spare_cap bytes (XIV_D3D_SPARE_MB, default
 * 256).
 */
typedef struct Spare {
	ID3D12Resource *res;
	D3D12_RESOURCE_DESC d;
	D3D12_RESOURCE_STATES state;
	uint64_t bytes;
	uint32_t h;
	struct Spare *next, *prev; /* in its bucket */
	struct Spare *newer, *older; /* by age, for eviction */
} Spare;

#define SPARE_BUCKETS 1024

static Spare *g_spare[SPARE_BUCKETS], *g_spare_newest, *g_spare_oldest;
static Spare *g_retiring[NF]; /* dropped during frame i, by next */
static uint64_t g_spare_bytes, g_spare_cap;
static uint32_t g_spare_hits, g_spare_misses;

static int desc_same(const D3D12_RESOURCE_DESC *a,
		     const D3D12_RESOURCE_DESC *b)
{
	return a->Dimension == b->Dimension && a->Width == b->Width &&
	       a->Height == b->Height &&
	       a->DepthOrArraySize == b->DepthOrArraySize &&
	       a->MipLevels == b->MipLevels && a->Format == b->Format &&
	       a->SampleDesc.Count == b->SampleDesc.Count &&
	       a->Layout == b->Layout && a->Flags == b->Flags;
}

static uint32_t desc_hash(const D3D12_RESOURCE_DESC *d)
{
	uint64_t v[5] = { d->Width,
			  (uint64_t)d->Height << 32 | d->DepthOrArraySize,
			  (uint64_t)d->MipLevels << 32 | d->Format,
			  (uint64_t)d->Dimension << 32 | d->Flags,
			  (uint64_t)d->Layout << 32 | d->SampleDesc.Count };

	return (uint32_t)fnv64(v, sizeof(v));
}

static void spare_unlink(Spare *e)
{
	uint32_t b = e->h % SPARE_BUCKETS;

	if (e->prev)
		e->prev->next = e->next;
	else
		g_spare[b] = e->next;
	if (e->next)
		e->next->prev = e->prev;
	if (e->newer)
		e->newer->older = e->older;
	else
		g_spare_newest = e->older;
	if (e->older)
		e->older->newer = e->newer;
	else
		g_spare_oldest = e->newer;
	g_spare_bytes -= e->bytes;
}

/* A resource like d from the spares, or a new one in state *st. */
static HRESULT res_get(const D3D12_RESOURCE_DESC *d,
		       D3D12_RESOURCE_STATES *st, ID3D12Resource **out)
{
	uint32_t h = desc_hash(d);

	for (Spare *e = g_spare[h % SPARE_BUCKETS]; e; e = e->next) {
		if (e->h != h || !desc_same(&e->d, d))
			continue;
		spare_unlink(e);
		*out = e->res;
		*st = e->state;
		free(e);
		g_spare_hits++;
		return S_OK;
	}
	D3D12_HEAP_PROPERTIES hp;

	memset(&hp, 0, sizeof(hp));
	hp.Type = D3D12_HEAP_TYPE_DEFAULT;
	g_spare_misses++;
	return create_committed(&hp, d, *st, out);
}

/* Drops r, in state st once this frame's commands have run. */
static void res_put(ID3D12Resource *r, D3D12_RESOURCE_STATES st)
{
	Spare *e;

	if (!r)
		return;
	if (!g_spare_cap) {
		const char *mb = getenv("XIV_D3D_SPARE_MB");

		g_spare_cap = (mb ? strtoull(mb, NULL, 0) : 256) << 20;
	}
	e = calloc(1, sizeof(*e));
	if (!e || g_spare_cap < (1u << 20)) {
		free(e);
		defer_release(r);
		return;
	}
	e->res = r;
	e->d = ID3D12Resource_GetDesc(r);
	e->state = st;
	e->bytes = ID3D12Device_GetResourceAllocationInfo(g_dev, 0, 1, &e->d)
			   .SizeInBytes;
	e->h = desc_hash(&e->d);
	e->next = g_retiring[g_fi];
	g_retiring[g_fi] = e;
}

/* Frame i is done on the GPU: what it dropped becomes spare. */
static void spares_retire(uint32_t i)
{
	for (Spare *e = g_retiring[i], *n; e; e = n) {
		uint32_t b = e->h % SPARE_BUCKETS;

		n = e->next;
		e->prev = NULL;
		e->next = g_spare[b];
		if (e->next)
			e->next->prev = e;
		g_spare[b] = e;
		e->newer = NULL;
		e->older = g_spare_newest;
		if (g_spare_newest)
			g_spare_newest->newer = e;
		else
			g_spare_oldest = e;
		g_spare_newest = e;
		g_spare_bytes += e->bytes;
	}
	g_retiring[i] = NULL;
	while (g_spare_bytes > g_spare_cap && g_spare_oldest) {
		Spare *e = g_spare_oldest;

		spare_unlink(e);
		ID3D12Resource_Release(e->res);
		free(e);
	}
}

static ID3D12Resource *buffer_new(D3D12_HEAP_TYPE heap, uint64_t size,
				  D3D12_RESOURCE_STATES state)
{
	D3D12_HEAP_PROPERTIES hp;
	D3D12_RESOURCE_DESC d = buffer_desc(size);
	ID3D12Resource *r = NULL;

	memset(&hp, 0, sizeof(hp));
	hp.Type = heap;
	if (FAILED(create_committed(&hp, &d, state, &r)))
		return NULL;
	return r;
}

static Page *page_new(uint64_t size)
{
	Page *p = calloc(1, sizeof(*p));
	D3D12_RANGE none = { 0, 0 };

	if (!p)
		return NULL;
	p->res = buffer_new(D3D12_HEAP_TYPE_UPLOAD, size,
			    D3D12_RESOURCE_STATE_GENERIC_READ);
	if (!p->res ||
	    FAILED(ID3D12Resource_Map(p->res, 0, &none, (void **)&p->cpu))) {
		if (p->res)
			ID3D12Resource_Release(p->res);
		free(p);
		rt_log("[d3d12] no upload memory for %llu bytes\n",
		       (unsigned long long)size);
		return NULL;
	}
	p->gpu = ID3D12Resource_GetGPUVirtualAddress(p->res);
	p->size = size;
	return p;
}

/* Upload memory for this frame: where to write it and where the GPU reads */
typedef struct Up {
	uint8_t *cpu;
	D3D12_GPU_VIRTUAL_ADDRESS gpu;
	ID3D12Resource *res;
	uint64_t off;
} Up;

static int up_alloc(uint64_t n, uint64_t align, Up *u)
{
	Frame *f = &g_fr[g_fi];
	Page *p = f->pages;
	uint64_t at = p ? (p->used + align - 1) & ~(align - 1) : 0;

	if (!p || at + n > p->size) {
		if (n > UP_PAGE / 2) {
			/* its own page, behind the one being filled */
			p = page_new((n + 0xFFFF) & ~0xFFFFull);
			if (!p)
				return 0;
			if (f->pages) {
				p->next = f->pages->next;
				f->pages->next = p;
			} else {
				f->pages = p;
			}
		} else {
			if (g_free_pages) {
				p = g_free_pages;
				g_free_pages = p->next;
				g_npool--;
			} else if (!(p = page_new(UP_PAGE))) {
				return 0;
			}
			p->used = 0;
			p->next = f->pages;
			f->pages = p;
		}
		at = 0;
	}
	p->used = at + n;
	u->cpu = p->cpu + at;
	u->gpu = p->gpu + at;
	u->res = p->res;
	u->off = at;
	g_frame_upload += n;
	return 1;
}

static void defer_release(void *obj)
{
	Frame *f = &g_fr[g_fi];

	if (!obj)
		return;
	if (f->ndead == f->cap_dead) {
		f->cap_dead = f->cap_dead ? 2 * f->cap_dead : 64;
		f->dead = realloc(f->dead, f->cap_dead * sizeof(*f->dead));
	}
	f->dead[f->ndead++] = obj;
}

/* GPU time per frame from timestamps, read once the frame is done. */
static ID3D12QueryHeap *g_qheap;
static ID3D12Resource *g_qread;
static UINT64 *g_qmap, g_ts_freq;
static uint64_t g_gpu_ns, g_gpu_n;

static void frame_recycle(uint32_t i)
{
	Frame *f = &g_fr[i];

	for (Page *p = f->pages, *n; p; p = n) {
		n = p->next;
		if (p->size == UP_PAGE && g_npool < UP_POOL) {
			p->next = g_free_pages;
			g_free_pages = p;
			g_npool++;
		} else {
			ID3D12Resource_Release(p->res);
			free(p);
		}
	}
	f->pages = NULL;
	spares_retire(i);
	for (uint32_t k = 0; k < f->ndead; ++k)
		IUnknown_Release(f->dead[k]);
	f->ndead = 0;
	if (f->timed == 2 && g_qmap && g_ts_freq) {
		UINT64 a = g_qmap[2 * i], b = g_qmap[2 * i + 1];

		if (b > a) {
			g_gpu_ns += (b - a) * 1000000000ull / g_ts_freq;
			g_gpu_n++;
		}
		f->timed = 0;
	}
}

/* --- resource states ---------------------------------------------------- */
static D3D12_RESOURCE_BARRIER g_bar[64];
static UINT g_nbar;

static void flush_barriers(void)
{
	if (g_nbar)
		ID3D12GraphicsCommandList_ResourceBarrier(g_list, g_nbar,
							  g_bar);
	g_nbar = 0;
}

static void barrier(ID3D12Resource *r, UINT sub, D3D12_RESOURCE_STATES from,
		    D3D12_RESOURCE_STATES to)
{
	if (from == to)
		return;
	/* a whole-resource transition still waiting joins the new one */
	for (UINT i = g_nbar; i-- > 0;) {
		D3D12_RESOURCE_BARRIER *b = &g_bar[i];

		if (b->Transition.pResource != r)
			continue;
		if (b->Transition.Subresource == ALL_SUB && sub == ALL_SUB &&
		    b->Transition.StateAfter == from) {
			if (b->Transition.StateBefore == to) {
				UINT after = g_nbar - i - 1;

				memmove(b, b + 1, after * sizeof(*b));
				g_nbar--;
			} else {
				b->Transition.StateAfter = to;
			}
			return;
		}
		break;
	}
	if (g_nbar == 64)
		flush_barriers();
	D3D12_RESOURCE_BARRIER *b = &g_bar[g_nbar++];

	memset(b, 0, sizeof(*b));
	b->Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
	b->Transition.pResource = r;
	b->Transition.Subresource = sub;
	b->Transition.StateBefore = from;
	b->Transition.StateAfter = to;
}

/* --- the command list ---------------------------------------------------- */
static struct {
	int valid; /* the list holds what is below */
	ID3D12PipelineState *pso;
	uint32_t topo, sref, bf;
	D3D12_VERTEX_BUFFER_VIEW vbv[G9_MAX_STREAMS + 1];
	D3D12_INDEX_BUFFER_VIEW ibv;
	D3D12_VIEWPORT vp;
	D3D12_RECT sc;
	/* constants: what was uploaded last, in which list, and if it is set */
	uint8_t cache[3][4416];
	uint32_t clen[3];
	uint64_t cserial[3];
	D3D12_GPU_VIRTUAL_ADDRESS cb[3];
	int cb_set[3];
	/* texture and sampler tables, per stage (pixel, vertex) */
	uint32_t srv_ids[2][16], srv_n[2];
	uint64_t srv_serial[2];
	D3D12_GPU_DESCRIPTOR_HANDLE srv_tab[2];
	uint32_t samp_ids[2][16], samp_n[2];
	D3D12_GPU_DESCRIPTOR_HANDLE samp_tab[2];
	D3D12_GPU_DESCRIPTOR_HANDLE set_tab[RP_N];
} g_b;

static int g_targets_dirty = 1;

static void begin_list(int frame_start)
{
	ID3D12DescriptorHeap *h[2] = { g_vis_srv, g_vis_samp };

	ID3D12GraphicsCommandList_Reset(g_list, g_fr[g_fi].alloc, NULL);
	ID3D12GraphicsCommandList_SetDescriptorHeaps(g_list, 2, h);
	ID3D12GraphicsCommandList_SetGraphicsRootSignature(g_list, g_root);
	g_b.valid = 0;
	memset(g_b.cb_set, 0, sizeof(g_b.cb_set));
	g_targets_dirty = 1;
	g_serial++;
	g_gen++;
	if (frame_start && g_qheap) {
		ID3D12GraphicsCommandList_EndQuery(g_list, g_qheap,
						   D3D12_QUERY_TYPE_TIMESTAMP,
						   2 * g_fi);
		g_fr[g_fi].timed = 1;
	}
}

static void submit(void)
{
	ID3D12CommandList *l = (ID3D12CommandList *)g_list;

	flush_barriers();
	ID3D12GraphicsCommandList_Close(g_list);
	ID3D12CommandQueue_ExecuteCommandLists(g_queue, 1, &l);
	ID3D12CommandQueue_Signal(g_queue, g_fence, ++g_fence_val);
	g_fr[g_fi].fence = g_fence_val;
}

static void wait_fence(UINT64 v)
{
	if (ID3D12Fence_GetCompletedValue(g_fence) >= v)
		return;
	ID3D12Fence_SetEventOnCompletion(g_fence, v, g_fence_ev);
	WaitForSingleObject(g_fence_ev, INFINITE);
}

/* Runs what is recorded, waits for the GPU and carries on in a new list. */
static void flush_wait(void)
{
	submit();
	wait_fence(g_fence_val);
	for (uint32_t i = 0; i < NF; ++i)
		frame_recycle(i);
	ID3D12CommandAllocator_Reset(g_fr[g_fi].alloc);
	g_srv_head = 0;
	g_frame_upload = 0;
	begin_list(0);
}

/* After a present: the next frame's context, once the GPU is done with it. */
static void frame_next(void)
{
	g_fi = (g_fi + 1) % NF;
	wait_fence(g_fr[g_fi].fence);
	frame_recycle(g_fi);
	ID3D12CommandAllocator_Reset(g_fr[g_fi].alloc);
	g_srv_head = 0;
	g_frame_upload = 0;
	begin_list(1);
}

/*
 * Room in the shader-visible heaps for what one operation may need. Called
 * before an operation records anything, since a flush starts a new list.
 */
static void sampler_reset(void);

static void ensure_room(uint32_t nsrv, uint32_t nsamp)
{
	if (g_srv_head + nsrv + GUARD > SRV_SEG ||
	    g_frame_upload > FLUSH_UPLOAD)
		flush_wait();
	if (g_samp_head + nsamp + GUARD > SAMP_HEAP) {
		flush_wait();
		sampler_reset();
	}
}

static uint32_t srv_slots(uint32_t n)
{
	uint32_t at = g_fi * SRV_SEG + g_srv_head;

	g_srv_head += n;
	return at;
}

static D3D12_CPU_DESCRIPTOR_HANDLE vis_srv_cpu(uint32_t at)
{
	D3D12_CPU_DESCRIPTOR_HANDLE h = g_vis_srv_cpu;

	h.ptr += (SIZE_T)at * g_srvp.inc;
	return h;
}

static D3D12_GPU_DESCRIPTOR_HANDLE vis_srv_gpu(uint32_t at)
{
	D3D12_GPU_DESCRIPTOR_HANDLE h = g_vis_srv_gpu;

	h.ptr += (UINT64)at * g_srvp.inc;
	return h;
}

static D3D12_CPU_DESCRIPTOR_HANDLE vis_samp_cpu(uint32_t at)
{
	D3D12_CPU_DESCRIPTOR_HANDLE h = g_vis_samp_cpu;

	h.ptr += (SIZE_T)at * g_sampp.inc;
	return h;
}

static D3D12_GPU_DESCRIPTOR_HANDLE vis_samp_gpu(uint32_t at)
{
	D3D12_GPU_DESCRIPTOR_HANDLE h = g_vis_samp_gpu;

	h.ptr += (UINT64)at * g_sampp.inc;
	return h;
}

static void set_table(int param, D3D12_GPU_DESCRIPTOR_HANDLE h)
{
	if (g_b.valid && g_b.set_tab[param].ptr == h.ptr)
		return;
	ID3D12GraphicsCommandList_SetGraphicsRootDescriptorTable(g_list, param,
								 h);
	g_b.set_tab[param] = h;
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

static UINT fmt_support(DXGI_FORMAT f)
{
	D3D12_FEATURE_DATA_FORMAT_SUPPORT s;

	memset(&s, 0, sizeof(s));
	s.Format = f;
	if (!g_dev || FAILED(ID3D12Device_CheckFeatureSupport(
			      g_dev, D3D12_FEATURE_FORMAT_SUPPORT, &s,
			      sizeof(s))))
		return 0;
	return s.Support1;
}

/* Whether a target format blends; a pipeline that blends one fails. */
static int blendable(DXGI_FORMAT f)
{
	static uint8_t known[256];

	if (f >= 256)
		return 0;
	if (!known[f])
		known[f] = fmt_support(f) & D3D12_FORMAT_SUPPORT1_BLENDABLE ?
				   2 :
				   1;
	return known[f] == 2;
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
	UINT sup = fmt_support(use == G9_USE_SAMPLE ? m.srv : m.rtv);

	if (use == G9_USE_RT)
		return !!(sup & D3D12_FORMAT_SUPPORT1_RENDER_TARGET);
	if (use == G9_USE_DEPTH)
		return !!(sup & D3D12_FORMAT_SUPPORT1_DEPTH_STENCIL);
	return !!(sup & D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE);
}

int g9_msaa_ok(uint32_t f, int use, uint32_t samples)
{
	D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS q;

	if (!g_dev || samples < 2 || samples > 16 || use == G9_USE_SAMPLE ||
	    !format_listed(f, use) || f == F_NULL)
		return 0;
	memset(&q, 0, sizeof(q));
	q.Format = dx_fmt(f).rtv;
	q.SampleCount = samples;
	return SUCCEEDED(ID3D12Device_CheckFeatureSupport(
		       g_dev, D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS, &q,
		       sizeof(q))) &&
	       q.NumQualityLevels > 0;
}

/* --- resources ---------------------------------------------------------- */
struct G9Tex {
	int type, use;
	uint32_t fmt, w, h, d, levels, layers;
	DxFmt f;
	ID3D12Resource *res;
	D3D12_RESOURCE_STATES state;
	uint32_t srv, srv_srgb; /* descriptor ids in g_srvp, 0 for none */
	/* render target views by face * 16 + level, plain and sRGB */
	uint32_t rtv[6 * 16][2];
	uint32_t dsv, dsv_ro;
	int rt_ok; /* can be drawn into */
	int mips; /* mipmapped by drawing (AUTOGENMIPMAP) */
	uint32_t samples; /* 1, or a multisampled target */
	struct G9Tex *resolved; /* a multisampled target's single-sample twin */
};

struct G9Buf {
	ID3D12Resource *res;
	D3D12_GPU_VIRTUAL_ADDRESS gpu;
	uint32_t size, gen;
	D3D12_RESOURCE_STATES state;
};

static void tex_state(G9Tex *t, D3D12_RESOURCE_STATES s)
{
	barrier(t->res, ALL_SUB, t->state, s);
	t->state = s;
}

/* Buffers drop back to COMMON at the end of every command list. */
static void buf_state(G9Buf *b, D3D12_RESOURCE_STATES s)
{
	if (b->gen != g_gen)
		b->state = D3D12_RESOURCE_STATE_COMMON, b->gen = g_gen;
	barrier(b->res, ALL_SUB, b->state, s);
	b->state = s;
}

static void level_dims(const G9Tex *t, uint32_t level, uint32_t *w,
		       uint32_t *h, uint32_t *d)
{
	*w = t->w >> level ? t->w >> level : 1;
	*h = t->h >> level ? t->h >> level : 1;
	*d = t->d >> level ? t->d >> level : 1;
}

static uint32_t subres(const G9Tex *t, uint32_t face, uint32_t level)
{
	return (t->type == G9_TEX_CUBE ? face : 0) * t->levels + level;
}

static void srv_desc(const G9Tex *t, DXGI_FORMAT f, uint32_t first,
		     uint32_t count, D3D12_SHADER_RESOURCE_VIEW_DESC *d)
{
	memset(d, 0, sizeof(*d));
	d->Format = f;
	d->Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
	if (t->type == G9_TEX_CUBE) {
		d->ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBE;
		d->TextureCube.MostDetailedMip = first;
		d->TextureCube.MipLevels = count;
	} else if (t->type == G9_TEX_3D) {
		d->ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D;
		d->Texture3D.MostDetailedMip = first;
		d->Texture3D.MipLevels = count;
	} else {
		d->ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
		d->Texture2D.MostDetailedMip = first;
		d->Texture2D.MipLevels = count;
	}
}

/* One level (and face) of a texture, as a 2D texture or a 2D array. */
static void level_srv_desc(const G9Tex *t, uint32_t face, uint32_t level,
			   D3D12_SHADER_RESOURCE_VIEW_DESC *d)
{
	memset(d, 0, sizeof(*d));
	d->Format = t->f.srv;
	d->Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
	if (t->type == G9_TEX_CUBE) {
		d->ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
		d->Texture2DArray.MostDetailedMip = level;
		d->Texture2DArray.MipLevels = 1;
		d->Texture2DArray.FirstArraySlice = face;
		d->Texture2DArray.ArraySize = 1;
	} else {
		d->ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
		d->Texture2D.MostDetailedMip = level;
		d->Texture2D.MipLevels = 1;
	}
}

static uint32_t srv_new(G9Tex *t, DXGI_FORMAT f)
{
	D3D12_SHADER_RESOURCE_VIEW_DESC d;
	uint32_t id = desc_new(&g_srvp);

	if (!id)
		return 0;
	srv_desc(t, f, 0, t->levels, &d);
	ID3D12Device_CreateShaderResourceView(g_dev, t->res, &d,
					      desc_cpu(&g_srvp, id));
	return id;
}

static G9Tex *tex_make(int type, uint32_t fmt, uint32_t w, uint32_t h,
		       uint32_t depth, uint32_t levels, int use,
		       uint32_t samples)
{
	PROF(P_TEX_NEW);

	if (!g_dev || fmt == F_NULL)
		return NULL;
	G9Tex *t = calloc(1, sizeof(*t));

	t->type = type, t->use = use, t->fmt = fmt;
	t->w = w ? w : 1, t->h = h ? h : 1, t->d = depth ? depth : 1;
	t->levels = levels ? levels : 1;
	t->layers = type == G9_TEX_CUBE ? 6 : 1;
	t->samples = samples > 1 ? samples : 1;
	t->f = dx_fmt(fmt);
	D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE;
	D3D12_RESOURCE_STATES st = D3D12_RESOURCE_STATE_COPY_DEST;

	if (use == G9_USE_RT) {
		flags |= D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
		st = D3D12_RESOURCE_STATE_RENDER_TARGET;
		t->rt_ok = 1;
	}
	if (use == G9_USE_DEPTH || t->f.depth) {
		flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
		st = D3D12_RESOURCE_STATE_DEPTH_WRITE;
		t->rt_ok = 0;
	}
	/* textures the game may ask to mipmap itself (AUTOGENMIPMAP) */
	if (use == G9_USE_SAMPLE && t->levels > 1 && !t->f.block &&
	    !t->f.depth && type != G9_TEX_3D && t->f.rtv &&
	    (fmt_support(t->f.rtv) & D3D12_FORMAT_SUPPORT1_RENDER_TARGET)) {
		flags |= D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
		t->mips = 1;
		t->rt_ok = 1;
	}
	D3D12_HEAP_PROPERTIES hp;
	D3D12_RESOURCE_DESC d;

	memset(&hp, 0, sizeof(hp));
	hp.Type = D3D12_HEAP_TYPE_DEFAULT;
	memset(&d, 0, sizeof(d));
	d.Dimension = type == G9_TEX_3D ? D3D12_RESOURCE_DIMENSION_TEXTURE3D :
					  D3D12_RESOURCE_DIMENSION_TEXTURE2D;
	d.Width = t->w, d.Height = t->h;
	d.DepthOrArraySize = (UINT16)(type == G9_TEX_3D ? t->d : t->layers);
	d.MipLevels = (UINT16)t->levels;
	d.Format = t->f.res;
	d.SampleDesc.Count = t->samples;
	d.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
	d.Flags = flags;
	HRESULT hr = res_get(&d, &st, &t->res);

	if (FAILED(hr)) {
		rt_log("[d3d12] texture %ux%ux%u format %08x (%d) use %d: %08lx\n",
		       w, h, depth, fmt, t->f.res, use, (unsigned long)hr);
		free(t);
		return NULL;
	}
	t->state = st;
	/* D3D9 never samples a multisampled surface: it is resolved first */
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
	tex_state(t, D3D12_RESOURCE_STATE_RESOLVE_SOURCE);
	tex_state(t->resolved, D3D12_RESOURCE_STATE_RESOLVE_DEST);
	flush_barriers();
	ID3D12GraphicsCommandList_ResolveSubresource(
		g_list, t->resolved->res, 0, t->res, 0, t->f.rtv);
	return t->resolved;
}

static DXGI_FORMAT rtv_format(const G9Tex *t, int srgb)
{
	return srgb && t->f.rtv_srgb ? t->f.rtv_srgb : t->f.rtv;
}

static D3D12_CPU_DESCRIPTOR_HANDLE rtv_of(G9Tex *t, uint32_t face,
					  uint32_t level, int srgb)
{
	uint32_t i = (face % 6) * 16 + (level & 15);

	srgb = srgb && t->f.rtv_srgb;
	if (!t->rtv[i][srgb]) {
		D3D12_RENDER_TARGET_VIEW_DESC d;
		uint32_t id = desc_new(&g_rtvp);

		memset(&d, 0, sizeof(d));
		d.Format = rtv_format(t, srgb);
		if (t->type == G9_TEX_CUBE) {
			d.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DARRAY;
			d.Texture2DArray.MipSlice = level;
			d.Texture2DArray.FirstArraySlice = face;
			d.Texture2DArray.ArraySize = 1;
		} else if (t->samples > 1) {
			d.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DMS;
		} else {
			d.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D;
			d.Texture2D.MipSlice = level;
		}
		ID3D12Device_CreateRenderTargetView(g_dev, t->res, &d,
						    desc_cpu(&g_rtvp, id));
		t->rtv[i][srgb] = id;
	}
	return desc_cpu(&g_rtvp, t->rtv[i][srgb]);
}

static D3D12_CPU_DESCRIPTOR_HANDLE dsv_of(G9Tex *t, int read_only)
{
	uint32_t *v = read_only ? &t->dsv_ro : &t->dsv;

	if (!*v) {
		D3D12_DEPTH_STENCIL_VIEW_DESC d;

		*v = desc_new(&g_dsvp);
		memset(&d, 0, sizeof(d));
		d.Format = t->f.rtv;
		d.ViewDimension = t->samples > 1 ?
					  D3D12_DSV_DIMENSION_TEXTURE2DMS :
					  D3D12_DSV_DIMENSION_TEXTURE2D;
		if (read_only)
			d.Flags = D3D12_DSV_FLAG_READ_ONLY_DEPTH |
				  (t->f.stencil ?
					   D3D12_DSV_FLAG_READ_ONLY_STENCIL :
					   0);
		ID3D12Device_CreateDepthStencilView(g_dev, t->res, &d,
						    desc_cpu(&g_dsvp, *v));
	}
	return desc_cpu(&g_dsvp, *v);
}

/* a texture the bound state still names is unbound before it goes */
static void forget_tex(G9Tex *t);

void g9_tex_destroy(G9Tex *t)
{
	PROF(P_FREE);

	if (!t)
		return;
	g9_tex_destroy(t->resolved);
	forget_tex(t);
	for (int i = 0; i < 6 * 16; ++i)
		for (int s = 0; s < 2; ++s)
			desc_free(&g_rtvp, t->rtv[i][s]);
	desc_free(&g_dsvp, t->dsv);
	desc_free(&g_dsvp, t->dsv_ro);
	desc_free(&g_srvp, t->srv);
	desc_free(&g_srvp, t->srv_srgb);
	res_put(t->res, t->state);
	free(t);
}

void g9_tex_upload(G9Tex *t, uint32_t face, uint32_t level, uint32_t x,
		   uint32_t y, uint32_t z, uint32_t w, uint32_t h, uint32_t d,
		   const void *src, uint32_t pitch, uint32_t slice)
{
	PROF(P_TEX_UP);

	if (!t || !src || level >= t->levels || !w || !h || t->samples > 1)
		return;
	ensure_room(0, 0);
	uint32_t x0 = x, y0 = y, x1 = x + w, y1 = y + h, nd = d ? d : 1;
	uint32_t lw, lh, ld;

	level_dims(t, level, &lw, &lh, &ld);
	if (t->f.block) {
		/* whole blocks; the last row and column may hang over */
		uint32_t bw = (lw + 3) & ~3u, bh = (lh + 3) & ~3u;

		x0 &= ~3u, y0 &= ~3u;
		x1 = (x1 + 3) & ~3u, y1 = (y1 + 3) & ~3u;
		x1 = x1 > bw ? bw : x1;
		y1 = y1 > bh ? bh : y1;
	}
	uint32_t cw = x1 - x0, ch = y1 - y0;
	uint32_t rows = t->f.block ? ch / 4 : ch;
	uint32_t row = t->f.block ? (cw / 4) * t->f.block : cw * t->f.vtexel;
	uint32_t up_pitch = (row + D3D12_TEXTURE_DATA_PITCH_ALIGNMENT - 1) &
			    ~(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT - 1);
	Up u;

	if (!rows || !row ||
	    !up_alloc((uint64_t)up_pitch * rows * nd,
		      D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT, &u))
		return;
	for (uint32_t k = 0; k < nd; ++k)
		for (uint32_t r = 0; r < rows; ++r) {
			const uint8_t *s = (const uint8_t *)src +
					   (size_t)k * slice +
					   (size_t)r * pitch;
			uint8_t *o = u.cpu + ((size_t)k * rows + r) * up_pitch;

			if (t->f.conv)
				dx_convert_row(t->f.conv, s, o, cw);
			else
				memcpy(o, s, row);
		}
	D3D12_TEXTURE_COPY_LOCATION dl, sl;

	memset(&dl, 0, sizeof(dl));
	dl.pResource = t->res;
	dl.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
	dl.SubresourceIndex = subres(t, face, level);
	memset(&sl, 0, sizeof(sl));
	sl.pResource = u.res;
	sl.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
	sl.PlacedFootprint.Offset = u.off;
	sl.PlacedFootprint.Footprint.Format = t->f.res;
	sl.PlacedFootprint.Footprint.Width = cw;
	sl.PlacedFootprint.Footprint.Height = ch;
	sl.PlacedFootprint.Footprint.Depth = nd;
	sl.PlacedFootprint.Footprint.RowPitch = up_pitch;
	tex_state(t, D3D12_RESOURCE_STATE_COPY_DEST);
	flush_barriers();
	ID3D12GraphicsCommandList_CopyTextureRegion(g_list, &dl, x0, y0, z, &sl,
						    NULL);
}

void g9_tex_read(G9Tex *t, uint32_t face, uint32_t level, void *dst,
		 uint32_t pitch)
{
	PROF(P_READ);

	if (!t || !dst || level >= t->levels || t->type == G9_TEX_3D ||
	    !(t = resolve(t)))
		return;
	uint32_t w, h, d;
	D3D12_RESOURCE_DESC rd = ID3D12Resource_GetDesc(t->res);
	D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp;
	UINT nrows;
	UINT64 rowsz, total;
	UINT sub = subres(t, face, level);

	level_dims(t, level, &w, &h, &d);
	ID3D12Device_GetCopyableFootprints(g_dev, &rd, sub, 1, 0, &fp, &nrows,
					   &rowsz, &total);
	ID3D12Resource *rb = buffer_new(D3D12_HEAP_TYPE_READBACK, total,
					D3D12_RESOURCE_STATE_COPY_DEST);

	if (!rb)
		return;
	D3D12_TEXTURE_COPY_LOCATION dl, sl;

	memset(&dl, 0, sizeof(dl));
	dl.pResource = rb;
	dl.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
	dl.PlacedFootprint = fp;
	memset(&sl, 0, sizeof(sl));
	sl.pResource = t->res;
	sl.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
	sl.SubresourceIndex = sub;
	tex_state(t, D3D12_RESOURCE_STATE_COPY_SOURCE);
	flush_barriers();
	ID3D12GraphicsCommandList_CopyTextureRegion(g_list, &dl, 0, 0, 0, &sl,
						    NULL);
	flush_wait();
	D3D12_RANGE all = { 0, (SIZE_T)total }, none = { 0, 0 };
	uint8_t *m = NULL;

	if (SUCCEEDED(ID3D12Resource_Map(rb, 0, &all, (void **)&m))) {
		uint32_t row = t->f.block ? ((w + 3) / 4) * t->f.block :
					    w * t->f.texel;
		uint32_t rows = t->f.block ? (h + 3) / 4 : h;

		for (uint32_t r = 0; r < rows; ++r) {
			const uint8_t *s = m + fp.Offset +
					   (size_t)r * fp.Footprint.RowPitch;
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
		ID3D12Resource_Unmap(rb, 0, &none);
	}
	ID3D12Resource_Release(rb);
}

/*
 * A buffer's real size: 64 KB at least, as D3D12 gives a committed buffer
 * anyway, then steps of a quarter of a power of two.
 */
static uint64_t buf_class(uint32_t size)
{
	uint64_t c = 65536;

	while (c < size)
		c *= 2;
	if (c > 65536)
		for (uint64_t q = c / 8; c - q >= size;)
			c -= q;
	return c;
}

G9Buf *g9_buf_create(uint32_t size)
{
	PROF(P_BUF_NEW);

	if (!g_dev || !size)
		return NULL;
	G9Buf *b = calloc(1, sizeof(*b));

	b->size = size;
	D3D12_RESOURCE_DESC d = buffer_desc(buf_class(size));
	D3D12_RESOURCE_STATES st = D3D12_RESOURCE_STATE_COMMON;

	if (FAILED(res_get(&d, &st, &b->res))) {
		free(b);
		return NULL;
	}
	b->gpu = ID3D12Resource_GetGPUVirtualAddress(b->res);
	b->state = D3D12_RESOURCE_STATE_COMMON;
	return b;
}

static void forget_buf(G9Buf *b);

void g9_buf_destroy(G9Buf *b)
{
	PROF(P_FREE);

	if (!b)
		return;
	forget_buf(b);
	/* Buffers are COMMON again once their command list has run. */
	res_put(b->res, D3D12_RESOURCE_STATE_COMMON);
	free(b);
}

void g9_buf_upload(G9Buf *b, uint32_t offset, const void *data, uint32_t size)
{
	PROF(P_BUF_UP);

	if (!b || !data || offset >= b->size)
		return;
	if (size > b->size - offset)
		size = b->size - offset;
	ensure_room(0, 0);
	Up u;

	if (!up_alloc(size, 16, &u))
		return;
	memcpy(u.cpu, data, size);
	buf_state(b, D3D12_RESOURCE_STATE_COPY_DEST);
	flush_barriers();
	ID3D12GraphicsCommandList_CopyBufferRegion(g_list, b->res, offset,
						   u.res, u.off, size);
}

/* --- shaders ------------------------------------------------------------ */
enum { V_READY, V_PENDING, V_FAILED };

typedef struct Variant {
	uint64_t key, id;
	ID3DBlob *code;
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

/*
 * Pipeline ids: the utility shaders, then one per variant. U_OVER is no
 * shader: util_quad draws U_BLIT blended over the target by source alpha.
 */
enum { U_VS = 1, U_BLIT, U_BLIT_ARR, U_FILL, U_OPAQUE, U_N, U_OVER = U_N };
static uint64_t g_next_id = 16;

static int job_orphan(struct Variant *v);
static void pso_forget(uint64_t id);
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
		pso_forget(v->id);
		if (job_orphan(v))
			continue;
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
 * Compiles v->src, or takes the copy from the disk cache. Runs on a
 * compile worker or, with XIV_D3D_SYNC=1, on the caller. D3D12 shaders are
 * only bytecode, so this touches nothing but the variant.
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
			rt_log("[d3d12] shader %08x does not compile: %s\n",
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
	v->code = code;
	InterlockedExchange(&v->state, V_READY);
}

/*
 * Compile workers. A new variant is read from the disk cache or compiled
 * in the background, and its draws are skipped until it is ready: a
 * missing effect for a frame or two rather than a frozen game.
 */
static SRWLOCK g_job_lock = SRWLOCK_INIT;
static CONDITION_VARIABLE g_job_cv = CONDITION_VARIABLE_INIT;
static Variant *g_jobs, **g_jobs_tail = &g_jobs;
static int g_sync_compile, g_workers;

static void variant_free(Variant *v)
{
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
		build_variant(v, blob_load(v->ckey));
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
			build_variant(v, blob_load(v->ckey));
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
	v->id = g_next_id++;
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
		rt_log("[d3d12] shader %08x: %s\n", s->info.hash, err);
		free(src);
		v->state = V_FAILED;
		return NULL;
	}
	const char *target = v->pixel ? "ps_5_0" : "vs_5_0";

	v->ckey = fnv64(src, len) ^ fnv64(target, 6) ^
		  D3DCOMPILE_OPTIMIZATION_LEVEL3;
	if (g_dump_dir) {
		char path[1200];

		snprintf(path, sizeof(path), "%s\\%08x_%016llx.%s.hlsl",
			 g_dump_dir, s->info.hash, (unsigned long long)key,
			 v->pixel ? "ps" : "vs");
		FILE *f = fopen(path, "wb");

		if (f) {
			fwrite(src, 1, len, f);
			fclose(f);
		}
	}
	if (g_sync_compile) {
		v->src = src, v->len = len;
		build_variant(v, blob_load(v->ckey));
		free(v->src), v->src = NULL;
		return v->state == V_READY ? v : NULL;
	}
	v->src = realloc(src, len + 1), v->len = len;
	job_push(v);
	return NULL;
}

/* --- pipeline state objects ---------------------------------------------- */
typedef struct BlendKey {
	uint8_t blend, src, dst, op, src_a, dst_a, op_a, a2c;
	uint8_t mask[G9_MAX_RT];
} BlendKey;

typedef struct DepthKey {
	uint8_t z, zw, zf, st, two, sread, swrite;
	uint8_t f[4], cf[4];
} DepthKey;

typedef struct RastKey {
	uint8_t cull, fill, pad[2];
	int32_t bias;
	float slope;
} RastKey;

typedef struct Attr {
	uint8_t used, slot, inst, pad;
	uint16_t fmt, offset;
} Attr;

typedef struct PsoKey {
	uint64_t vs, ps; /* variant ids, or U_* */
	Attr attr[16];
	BlendKey b;
	DepthKey d;
	uint8_t topo, nrt, samples;
	RastKey r;
	uint32_t rtv[G9_MAX_RT], dsv;
} PsoKey;

/*
 * A cached pipeline. Ones for game shaders are built by the pipeline
 * workers; the slot keeps the description and shaders until then.
 */
typedef struct PsoSlot {
	ID3D12PipelineState *volatile p;
	volatile LONG state;
	int orphan;
	struct PsoSlot *job_next;
	D3D12_GRAPHICS_PIPELINE_STATE_DESC d;
	D3D12_INPUT_ELEMENT_DESC e[16];
	WCHAR name[17];
	ID3DBlob *vs, *ps;
	uint64_t vsid, psid;
} PsoSlot;

static Cache g_pso_c;
static uint64_t *g_dead_ids;
static uint32_t g_ndead_ids, g_cap_dead_ids;

static int cmp_func(uint32_t f)
{
	return f >= 1 && f <= 8 ? (int)f : 8;
}

static int stencil_op(uint32_t o)
{
	return o >= 1 && o <= 8 ? (int)o : 1;
}

/*
 * Pipelines made in earlier runs, kept in a driver pipeline library in the
 * shader cache folder. Creating a pipeline takes milliseconds, and a new
 * scene asks for hundreds. The file is rewritten when new ones were made.
 */
static ID3D12PipelineLibrary *g_lib;
static SRWLOCK g_lib_lock = SRWLOCK_INIT;
static volatile LONG g_lib_dirty, g_lib_hits;

static void lib_path(char *path, size_t n)
{
	snprintf(path, n, "%s\\pipelines-d3d12.bin", g_cache_dir);
}

static void lib_init(void)
{
	ID3D12Device1 *d1;
	char path[1200];
	size_t n = 0;
	void *b;

	if (!g_cache_dir[0] ||
	    FAILED(ID3D12Device_QueryInterface(g_dev, &IID_ID3D12Device1,
					       (void **)&d1)))
		return;
	lib_path(path, sizeof(path));
	b = plat_read_file(path, &n);
	/* The library reads from b for as long as it lives. */
	if (!b || FAILED(ID3D12Device1_CreatePipelineLibrary(
			  d1, b, n, &IID_ID3D12PipelineLibrary,
			  (void **)&g_lib))) {
		if (b)
			rt_log("[d3d12] pipeline cache is from another driver; starting over\n");
		free(b);
		if (FAILED(ID3D12Device1_CreatePipelineLibrary(
			    d1, NULL, 0, &IID_ID3D12PipelineLibrary,
			    (void **)&g_lib)))
			g_lib = NULL;
	}
	ID3D12Device1_Release(d1);
}

static void lib_write(void)
{
	char path[1200], tmp[1220];

	if (!InterlockedExchange(&g_lib_dirty, 0))
		return;
	AcquireSRWLockExclusive(&g_lib_lock);
	SIZE_T n = ID3D12PipelineLibrary_GetSerializedSize(g_lib);
	void *b = malloc(n);

	if (b && FAILED(ID3D12PipelineLibrary_Serialize(g_lib, b, n)))
		free(b), b = NULL;
	ReleaseSRWLockExclusive(&g_lib_lock);
	if (!b)
		return;
	lib_path(path, sizeof(path));
	snprintf(tmp, sizeof(tmp), "%s.%lu", path, GetCurrentProcessId());
	FILE *f = fopen(tmp, "wb");

	if (f) {
		fwrite(b, 1, n, f);
		fclose(f);
		MoveFileExA(tmp, path, MOVEFILE_REPLACE_EXISTING);
	}
	free(b);
}

/* A pipeline's name in the library: its shaders' code and its state. */
static void lib_name(WCHAR name[17], const PsoKey *k, ID3DBlob *vs,
		     ID3DBlob *ps)
{
	PsoKey rest = *k;
	uint64_t h;

	rest.vs = fnv64(ID3D10Blob_GetBufferPointer(vs),
			ID3D10Blob_GetBufferSize(vs));
	rest.ps = fnv64(ID3D10Blob_GetBufferPointer(ps),
			ID3D10Blob_GetBufferSize(ps));
	h = fnv64(&rest, sizeof(rest));
	for (int i = 0; i < 16; ++i)
		name[i] = L"0123456789abcdef"[h >> (60 - 4 * i) & 15];
	name[16] = 0;
}

static ID3D12PipelineState *pso_build(PsoSlot *s)
{
	ID3D12PipelineState *p = NULL;
	HRESULT hr = E_FAIL;

	if (g_lib) {
		AcquireSRWLockShared(&g_lib_lock);
		hr = ID3D12PipelineLibrary_LoadGraphicsPipeline(
			g_lib, s->name, &s->d, &IID_ID3D12PipelineState,
			(void **)&p);
		ReleaseSRWLockShared(&g_lib_lock);
		if (SUCCEEDED(hr))
			InterlockedIncrement(&g_lib_hits);
	}
	if (FAILED(hr)) {
		hr = ID3D12Device_CreateGraphicsPipelineState(
			g_dev, &s->d, &IID_ID3D12PipelineState, (void **)&p);
		if (SUCCEEDED(hr) && g_lib) {
			AcquireSRWLockExclusive(&g_lib_lock);
			if (SUCCEEDED(ID3D12PipelineLibrary_StorePipeline(
				    g_lib, s->name, p)))
				InterlockedExchange(&g_lib_dirty, 1);
			ReleaseSRWLockExclusive(&g_lib_lock);
		}
	}
	if (FAILED(hr)) {
		rt_log("[d3d12] pipeline for shaders %llu/%llu: %08lx\n",
		       (unsigned long long)s->vsid,
		       (unsigned long long)s->psid, (unsigned long)hr);
		p = NULL;
	}
	ID3D10Blob_Release(s->vs), ID3D10Blob_Release(s->ps);
	s->vs = s->ps = NULL;
	return p;
}

/*
 * Pipeline workers. The driver can take hundreds of milliseconds to make
 * one pipeline, so draws with a new game shader are skipped until a
 * worker has it ready. They also write the pipeline cache file.
 */
static SRWLOCK g_pso_lock = SRWLOCK_INIT;
static CONDITION_VARIABLE g_pso_cv = CONDITION_VARIABLE_INIT;
static PsoSlot *g_pso_jobs, **g_pso_tail = &g_pso_jobs;
static int g_pso_workers, g_pso_save;

static DWORD WINAPI pso_worker(void *arg)
{
	(void)arg;
	SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
	for (;;) {
		AcquireSRWLockExclusive(&g_pso_lock);
		while (!g_pso_jobs && !g_pso_save)
			SleepConditionVariableSRW(&g_pso_cv, &g_pso_lock,
						  INFINITE, 0);
		PsoSlot *s = g_pso_jobs;

		if (s) {
			g_pso_jobs = s->job_next;
			if (!g_pso_jobs)
				g_pso_tail = &g_pso_jobs;
		} else {
			g_pso_save = 0;
		}
		ReleaseSRWLockExclusive(&g_pso_lock);
		if (!s) {
			lib_write();
			continue;
		}
		ID3D12PipelineState *p = pso_build(s);

		AcquireSRWLockExclusive(&g_pso_lock);
		int orphan = s->orphan;

		s->p = p;
		InterlockedExchange(&s->state, p ? V_READY : V_FAILED);
		ReleaseSRWLockExclusive(&g_pso_lock);
		if (orphan) {
			if (p)
				ID3D12PipelineState_Release(p);
			free(s);
		}
	}
	return 0;
}

/* Queues s for a worker: 0 if there are none. */
static int pso_push(PsoSlot *s)
{
	if (!g_pso_workers) {
		for (int i = 0; i < 2; ++i) {
			HANDLE h = CreateThread(NULL, 0, pso_worker, NULL, 0,
						NULL);
			if (h)
				CloseHandle(h), g_pso_workers++;
		}
		if (!g_pso_workers)
			return 0;
	}
	AcquireSRWLockExclusive(&g_pso_lock);
	s->job_next = NULL;
	*g_pso_tail = s;
	g_pso_tail = &s->job_next;
	ReleaseSRWLockExclusive(&g_pso_lock);
	WakeConditionVariable(&g_pso_cv);
	return 1;
}

/* Frees a slot, or leaves it to the worker still building it. */
static void pso_drop(PsoSlot *s)
{
	AcquireSRWLockExclusive(&g_pso_lock);
	int pending = s->state == V_PENDING;

	if (pending)
		s->orphan = 1;
	ReleaseSRWLockExclusive(&g_pso_lock);
	if (pending)
		return;
	if (s->p)
		defer_release(s->p);
	free(s);
}

static void lib_save(void)
{
	if (!g_lib || !g_lib_dirty)
		return;
	if (!g_pso_workers) {
		lib_write();
		return;
	}
	AcquireSRWLockExclusive(&g_pso_lock);
	g_pso_save = 1;
	ReleaseSRWLockExclusive(&g_pso_lock);
	WakeConditionVariable(&g_pso_cv);
}

static ID3D12PipelineState *pso_get(const PsoKey *k, ID3DBlob *vs,
				    ID3DBlob *ps, const SmInfo *vi)
{
	uint64_t h;
	PsoSlot *s = cache_get(&g_pso_c, k, sizeof(*k), &h);

	if (s)
		return s->state == V_READY ? s->p : NULL;
	PROF(P_PSO);
	D3D12_GRAPHICS_PIPELINE_STATE_DESC d;
	D3D12_BLEND_DESC *bs = &d.BlendState;
	D3D12_RASTERIZER_DESC *rs = &d.RasterizerState;
	D3D12_DEPTH_STENCIL_DESC *ds = &d.DepthStencilState;
	D3D12_INPUT_ELEMENT_DESC e[16];
	UINT ne = 0;

	memset(&d, 0, sizeof(d));
	d.pRootSignature = g_root;
	d.VS.pShaderBytecode = ID3D10Blob_GetBufferPointer(vs);
	d.VS.BytecodeLength = ID3D10Blob_GetBufferSize(vs);
	d.PS.pShaderBytecode = ID3D10Blob_GetBufferPointer(ps);
	d.PS.BytecodeLength = ID3D10Blob_GetBufferSize(ps);
	bs->AlphaToCoverageEnable = k->b.a2c;
	bs->IndependentBlendEnable = TRUE;
	for (int i = 0; i < G9_MAX_RT; ++i) {
		D3D12_RENDER_TARGET_BLEND_DESC *r = &bs->RenderTarget[i];

		r->BlendEnable = k->b.blend && i < k->nrt &&
				 blendable(k->rtv[i]);
		r->SrcBlend = dx_blend(k->b.src, 0);
		r->DestBlend = dx_blend(k->b.dst, 0);
		r->BlendOp = k->b.op >= 1 && k->b.op <= 5 ? k->b.op : 1;
		r->SrcBlendAlpha = dx_blend(k->b.src_a, 1);
		r->DestBlendAlpha = dx_blend(k->b.dst_a, 1);
		r->BlendOpAlpha = k->b.op_a >= 1 && k->b.op_a <= 5 ? k->b.op_a :
								      1;
		r->LogicOp = D3D12_LOGIC_OP_NOOP;
		r->RenderTargetWriteMask = k->b.mask[i] & 15;
	}
	d.SampleMask = UINT_MAX;
	rs->FillMode = k->r.fill ? D3D12_FILL_MODE_WIREFRAME :
				   D3D12_FILL_MODE_SOLID;
	/* D3D9's front faces are clockwise, as D3D12's by default */
	rs->CullMode = k->r.cull == 2 ? D3D12_CULL_MODE_FRONT :
		       k->r.cull == 3 ? D3D12_CULL_MODE_BACK :
					D3D12_CULL_MODE_NONE;
	rs->DepthBias = k->r.bias;
	rs->SlopeScaledDepthBias = k->r.slope;
	rs->DepthClipEnable = TRUE;
	ds->DepthEnable = k->d.z;
	ds->DepthWriteMask = k->d.zw ? D3D12_DEPTH_WRITE_MASK_ALL :
				       D3D12_DEPTH_WRITE_MASK_ZERO;
	ds->DepthFunc = cmp_func(k->d.zf);
	ds->StencilEnable = k->d.st;
	ds->StencilReadMask = k->d.sread;
	ds->StencilWriteMask = k->d.swrite;
	D3D12_DEPTH_STENCILOP_DESC *ff = &ds->FrontFace, *bf = &ds->BackFace;

	ff->StencilFailOp = stencil_op(k->d.f[0]);
	ff->StencilDepthFailOp = stencil_op(k->d.f[1]);
	ff->StencilPassOp = stencil_op(k->d.f[2]);
	ff->StencilFunc = cmp_func(k->d.f[3]);
	*bf = *ff;
	if (k->d.two) {
		bf->StencilFailOp = stencil_op(k->d.cf[0]);
		bf->StencilDepthFailOp = stencil_op(k->d.cf[1]);
		bf->StencilPassOp = stencil_op(k->d.cf[2]);
		bf->StencilFunc = cmp_func(k->d.cf[3]);
	}
	for (uint32_t i = 0; vi && i < vi->nin; ++i) {
		uint32_t reg = vi->in[i].reg & 15;
		const Attr *a = &k->attr[reg];

		if (!a->used)
			continue;
		e[ne].SemanticName = sm_hlsl_semantic(vi->in[i].usage);
		e[ne].SemanticIndex = vi->in[i].index;
		e[ne].Format = a->fmt;
		e[ne].InputSlot = a->slot;
		e[ne].AlignedByteOffset = a->offset;
		e[ne].InputSlotClass =
			a->inst ? D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA :
				  D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA;
		e[ne].InstanceDataStepRate = a->inst;
		ne++;
	}
	d.InputLayout.pInputElementDescs = ne ? e : NULL;
	d.InputLayout.NumElements = ne;
	d.IBStripCutValue = D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED;
	d.PrimitiveTopologyType = k->topo;
	d.NumRenderTargets = k->nrt;
	for (int i = 0; i < k->nrt; ++i)
		d.RTVFormats[i] = k->rtv[i];
	d.DSVFormat = k->dsv;
	d.SampleDesc.Count = k->samples ? k->samples : 1;
	s = calloc(1, sizeof(*s));
	s->d = d;
	memcpy(s->e, e, ne * sizeof(*e));
	s->d.InputLayout.pInputElementDescs = ne ? s->e : NULL;
	s->vs = vs, s->ps = ps;
	ID3D10Blob_AddRef(vs), ID3D10Blob_AddRef(ps);
	s->vsid = k->vs, s->psid = k->ps;
	s->state = V_PENDING;
	if (g_lib)
		lib_name(s->name, k, vs, ps);
	/* a failed pipeline is remembered too, so it is not tried per draw */
	cache_put(&g_pso_c, k, sizeof(*k), h, s);
	if (k->ps >= 16 && !g_sync_compile && pso_push(s))
		return NULL;
	{
		PROF(P_PSO_LOAD);

		s->p = pso_build(s);
	}
	s->state = s->p ? V_READY : V_FAILED;
	return s->p;
}

/* A variant is gone: its pipelines go with the next sweep. */
static void pso_forget(uint64_t id)
{
	if (g_ndead_ids == g_cap_dead_ids) {
		g_cap_dead_ids = g_cap_dead_ids ? 2 * g_cap_dead_ids : 64;
		g_dead_ids = realloc(g_dead_ids,
				     g_cap_dead_ids * sizeof(*g_dead_ids));
	}
	g_dead_ids[g_ndead_ids++] = id;
}

static int cmp_u64(const void *a, const void *b)
{
	uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;

	return x < y ? -1 : x > y;
}

static int id_dead(uint64_t id)
{
	return id >= 16 && bsearch(&id, g_dead_ids, g_ndead_ids,
				   sizeof(*g_dead_ids), cmp_u64);
}

static void pso_sweep(void)
{
	Cache o = g_pso_c;

	qsort(g_dead_ids, g_ndead_ids, sizeof(*g_dead_ids), cmp_u64);
	memset(&g_pso_c, 0, sizeof(g_pso_c));
	for (uint32_t i = 0; i < o.cap; ++i) {
		const PsoKey *k = o.e[i].key;

		if (!o.e[i].h)
			continue;
		if (id_dead(k->vs) || id_dead(k->ps)) {
			pso_drop(o.e[i].val);
			free(o.e[i].key);
		} else {
			cache_place(&g_pso_c, &o.e[i]);
		}
	}
	free(o.e);
	g_ndead_ids = 0;
}

/* --- samplers ----------------------------------------------------------- */
static Cache g_samp_c, g_stab_c;

typedef struct SampKey {
	G9Sampler s;
	uint8_t compare, pad[3];
} SampKey;

/* A sampler's descriptor in g_sampp. */
static uint32_t sampler_id(const G9Sampler *gs, int compare)
{
	SampKey k;

	memset(&k, 0, sizeof(k));
	k.s = *gs;
	k.s.srgb = 0;
	k.s.lod_bias = 0; /* the shader applies it (SmAux) */
	k.compare = (uint8_t)compare;
	uint64_t h;
	uint32_t id = (uint32_t)(uintptr_t)cache_get(&g_samp_c, &k, sizeof(k),
						     &h);

	if (id)
		return id;
	D3D12_SAMPLER_DESC d;

	memset(&d, 0, sizeof(d));
	int aniso = gs->mag == 3 || gs->min == 3;
	int mag = gs->mag >= 2, min = gs->min >= 2, mip = gs->mip == 2;

	if (aniso && gs->max_aniso > 1)
		d.Filter = D3D12_FILTER_ANISOTROPIC;
	else
		d.Filter = (D3D12_FILTER)((min ? 0x10 : 0) | (mag ? 0x4 : 0) |
					  (mip ? 0x1 : 0));
	if (compare)
		d.Filter = (D3D12_FILTER)(d.Filter | 0x80);
	d.AddressU = gs->addr_u >= 1 && gs->addr_u <= 5 ? gs->addr_u : 1;
	d.AddressV = gs->addr_v >= 1 && gs->addr_v <= 5 ? gs->addr_v : 1;
	d.AddressW = gs->addr_w >= 1 && gs->addr_w <= 5 ? gs->addr_w : 1;
	d.MaxAnisotropy = gs->max_aniso < 1 ? 1 :
			  gs->max_aniso > 16 ? 16 :
					       gs->max_aniso;
	d.ComparisonFunc = compare ? D3D12_COMPARISON_FUNC_LESS_EQUAL :
				     D3D12_COMPARISON_FUNC_NEVER;
	uint32_t b = gs->border;

	d.BorderColor[0] = ((b >> 16) & 255) / 255.0f;
	d.BorderColor[1] = ((b >> 8) & 255) / 255.0f;
	d.BorderColor[2] = (b & 255) / 255.0f;
	d.BorderColor[3] = (b >> 24) / 255.0f;
	/* MAXMIPLEVEL is the largest level used; MIPFILTER NONE uses only it */
	d.MinLOD = (float)gs->max_level;
	d.MaxLOD = gs->mip ? D3D12_FLOAT32_MAX : (float)gs->max_level;
	id = desc_new(&g_sampp);
	if (!id)
		return 0;
	ID3D12Device_CreateSampler(g_dev, &d, desc_cpu(&g_sampp, id));
	cache_put(&g_samp_c, &k, sizeof(k), h, (void *)(uintptr_t)id);
	return id;
}

/* The sampler heap is full: everything but the utility tables goes. */
static void sampler_reset(void)
{
	cache_clear(&g_stab_c);
	g_samp_head = UTIL_SAMP;
	g_b.samp_n[0] = g_b.samp_n[1] = 0;
}

/* Descriptors from a pool, one after another into a shader-visible heap */
static void copy_descs(D3D12_CPU_DESCRIPTOR_HANDLE dst, const DescPool *p,
		       const uint32_t *ids, uint32_t n)
{
	D3D12_CPU_DESCRIPTOR_HANDLE src[16];
	UINT ones[16], nn = n;

	for (uint32_t i = 0; i < n; ++i)
		src[i] = desc_cpu(p, ids[i]), ones[i] = 1;
	ID3D12Device_CopyDescriptors(g_dev, 1, &dst, &nn, n, src, ones,
				     p->type);
}

static D3D12_GPU_DESCRIPTOR_HANDLE samp_table(int stage, const uint32_t *ids,
					      uint32_t n)
{
	if (g_b.samp_n[stage] == n &&
	    !memcmp(g_b.samp_ids[stage], ids, n * sizeof(*ids)))
		return g_b.samp_tab[stage];
	uint64_t h;
	uint32_t at = (uint32_t)(uintptr_t)cache_get(&g_stab_c, ids,
						     n * sizeof(*ids), &h);

	if (!at) {
		at = g_samp_head + 1;
		g_samp_head += n;
		copy_descs(vis_samp_cpu(at - 1), &g_sampp, ids, n);
		cache_put(&g_stab_c, ids, n * sizeof(*ids), h,
			  (void *)(uintptr_t)at);
	}
	memcpy(g_b.samp_ids[stage], ids, n * sizeof(*ids));
	g_b.samp_n[stage] = n;
	g_b.samp_tab[stage] = vis_samp_gpu(at - 1);
	return g_b.samp_tab[stage];
}

static D3D12_GPU_DESCRIPTOR_HANDLE srv_table(int stage, const uint32_t *ids,
					     uint32_t n)
{
	if (g_b.srv_serial[stage] == g_serial && g_b.srv_n[stage] == n &&
	    !memcmp(g_b.srv_ids[stage], ids, n * sizeof(*ids)))
		return g_b.srv_tab[stage];
	uint32_t at = srv_slots(n);

	copy_descs(vis_srv_cpu(at), &g_srvp, ids, n);
	memcpy(g_b.srv_ids[stage], ids, n * sizeof(*ids));
	g_b.srv_n[stage] = n;
	g_b.srv_serial[stage] = g_serial;
	g_b.srv_tab[stage] = vis_srv_gpu(at);
	return g_b.srv_tab[stage];
}

/* --- bound state -------------------------------------------------------- */
static G9Tex *g_rt[G9_MAX_RT];
static uint8_t g_rt_face[G9_MAX_RT], g_rt_level[G9_MAX_RT];
static G9Tex *g_ds;
static int g_srgb_write, g_ro;
/* what the bound targets mean for a pipeline */
static DXGI_FORMAT g_tfmt[G9_MAX_RT], g_tdsv;
static uint32_t g_tn, g_tsamples;
static uint32_t g_null_rtv;

static void forget_tex(G9Tex *t)
{
	for (int i = 0; i < G9_MAX_RT; ++i)
		if (g_rt[i] == t)
			g_rt[i] = NULL, g_targets_dirty = 1;
	if (g_ds == t)
		g_ds = NULL, g_targets_dirty = 1;
	/* its descriptors may come back for another texture */
	g_b.srv_serial[0] = g_b.srv_serial[1] = 0;
}

static void forget_buf(G9Buf *b)
{
	(void)b;
	memset(g_b.vbv, 0, sizeof(g_b.vbv));
	memset(&g_b.ibv, 0, sizeof(g_b.ibv));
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
}

/*
 * Puts the targets in their states and binds them; ro: the depth view
 * read-only (a draw samples it). States are checked every time, since
 * copies and resolves move them.
 */
static void bind_targets(int srgb, int ro)
{
	for (int i = 0; i < G9_MAX_RT; ++i)
		if (g_rt[i])
			tex_state(g_rt[i], D3D12_RESOURCE_STATE_RENDER_TARGET);
	if (g_ds)
		tex_state(g_ds, ro ? D3D12_RESOURCE_STATE_DEPTH_READ |
					     SRV_STATE :
				     D3D12_RESOURCE_STATE_DEPTH_WRITE);
	if (!g_targets_dirty && srgb == g_srgb_write && ro == g_ro)
		return;
	D3D12_CPU_DESCRIPTOR_HANDLE v[G9_MAX_RT], dsv;
	uint32_t n = 0, samples = 0;

	for (int i = 0; i < G9_MAX_RT; ++i) {
		if (g_rt[i]) {
			v[i] = rtv_of(g_rt[i], g_rt_face[i], g_rt_level[i],
				      srgb);
			g_tfmt[i] = rtv_format(g_rt[i], srgb);
			n = i + 1;
			if (!samples)
				samples = g_rt[i]->samples;
		} else {
			/* a gap below the last target: written nowhere */
			v[i] = desc_cpu(&g_rtvp, g_null_rtv);
			g_tfmt[i] = DXGI_FORMAT_B8G8R8A8_UNORM;
		}
	}
	if (g_ds) {
		dsv = dsv_of(g_ds, ro);
		if (!samples)
			samples = g_ds->samples;
	}
	g_tdsv = g_ds ? g_ds->f.rtv : DXGI_FORMAT_UNKNOWN;
	g_tn = n;
	g_tsamples = samples ? samples : 1;
	ID3D12GraphicsCommandList_OMSetRenderTargets(g_list, n, v, FALSE,
						     g_ds ? &dsv : NULL);
	g_targets_dirty = 0;
	g_srgb_write = srgb;
	g_ro = ro;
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

static void set_viewport(const D3D12_VIEWPORT *vp)
{
	if (!g_b.valid || memcmp(vp, &g_b.vp, sizeof(*vp))) {
		ID3D12GraphicsCommandList_RSSetViewports(g_list, 1, vp);
		g_b.vp = *vp;
	}
}

static void set_scissor(const D3D12_RECT *r)
{
	if (!g_b.valid || memcmp(r, &g_b.sc, sizeof(*r))) {
		ID3D12GraphicsCommandList_RSSetScissorRects(g_list, 1, r);
		g_b.sc = *r;
	}
}

/* --- utility drawing: scaled copies, mipmaps, the present ---------------- */
static const char UTIL_HLSL[] =
	"cbuffer U : register(b0) { float4 rect; float4 uv; float4 color;"
	" float4 z; };\n"
	"struct O { float4 p : SV_Position; float2 t : TEXCOORD0; };\n"
	"O vs(uint id : SV_VertexID) {\n"
	"  float2 q = float2(id & 1, id >> 1); O o;\n"
	"  o.p = float4(lerp(rect.xy, rect.zw, q), z.x, 1);\n"
	"  o.t = lerp(uv.xy, uv.zw, q); return o; }\n"
	"Texture2D T : register(t0); SamplerState S : register(s0);\n"
	"Texture2DArray TA : register(t1);\n"
	"float4 blit(O i) : SV_Target { return T.SampleLevel(S, i.t, 0); }\n"
	"float4 blit_arr(O i) : SV_Target\n"
	"{ return TA.SampleLevel(S, float3(i.t, 0), 0); }\n"
	"float4 fill(O i) : SV_Target { return color; }\n"
	"float4 opaque(O i) : SV_Target\n"
	"{ return float4(T.SampleLevel(S, i.t, 0).rgb, 1); }\n";

static ID3DBlob *g_util[U_N];
static D3D12_GPU_DESCRIPTOR_HANDLE g_util_samp[2]; /* point, linear */
static ID3D12Resource *g_default_attr;
static G9Tex *g_dummy[3];
static uint32_t g_point_id; /* a point sampler, for gaps in a table */

static ID3DBlob *compile_util(const char *entry, const char *target)
{
	ID3DBlob *code = NULL, *errs = NULL;

	if (FAILED(D3DCompile(UTIL_HLSL, sizeof(UTIL_HLSL) - 1, "util", NULL,
			      NULL, entry, target,
			      D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &code,
			      &errs))) {
		rt_log("[d3d12] utility shader %s: %s\n", entry,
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
	static const char *const entry[U_N] = { NULL,	   "vs",   "blit",
						"blit_arr", "fill", "opaque" };

	for (int i = U_VS; i < U_N; ++i) {
		const char *target = i == U_VS ? "vs_5_0" : "ps_5_0";

		g_util[i] = compile_util(entry[i], target);
		if (!g_util[i])
			return 0;
	}
	for (int i = 0; i < UTIL_SAMP; ++i) {
		D3D12_SAMPLER_DESC sd;

		memset(&sd, 0, sizeof(sd));
		sd.Filter = i ? D3D12_FILTER_MIN_MAG_MIP_LINEAR :
				D3D12_FILTER_MIN_MAG_MIP_POINT;
		sd.AddressU = sd.AddressV = sd.AddressW =
			D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
		sd.MaxLOD = D3D12_FLOAT32_MAX;
		ID3D12Device_CreateSampler(g_dev, &sd, vis_samp_cpu(i));
		g_util_samp[i] = vis_samp_gpu(i);
	}
	g_samp_head = UTIL_SAMP;
	G9Sampler pt;

	memset(&pt, 0, sizeof(pt));
	pt.addr_u = pt.addr_v = pt.addr_w = 3; /* CLAMP */
	pt.mag = pt.min = 1;
	g_point_id = sampler_id(&pt, 0);
	/* (0, 0, 0, 1) for vertex inputs nothing supplies */
	float zero[4] = { 0, 0, 0, 1 };
	D3D12_RANGE none = { 0, 0 };
	void *p = NULL;

	g_default_attr = buffer_new(D3D12_HEAP_TYPE_UPLOAD, 256,
				    D3D12_RESOURCE_STATE_GENERIC_READ);
	if (!g_default_attr ||
	    FAILED(ID3D12Resource_Map(g_default_attr, 0, &none, &p)))
		return 0;
	memcpy(p, zero, sizeof(zero));
	ID3D12Resource_Unmap(g_default_attr, 0, NULL);
	/* a write nowhere, for gaps between targets */
	D3D12_RENDER_TARGET_VIEW_DESC rd;

	memset(&rd, 0, sizeof(rd));
	rd.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
	rd.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D;
	g_null_rtv = desc_new(&g_rtvp);
	ID3D12Device_CreateRenderTargetView(g_dev, NULL, &rd,
					    desc_cpu(&g_rtvp, g_null_rtv));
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
		tex_state(t, SRV_STATE);
		g_dummy[i] = t;
	}
	return 1;
}

typedef D3D12_SHADER_RESOURCE_VIEW_DESC SrvDesc;

/* A texture table for a utility quad: one view, at t0 or t1. */
static D3D12_GPU_DESCRIPTOR_HANDLE util_srv(ID3D12Resource *res,
					    const SrvDesc *vd, int slot)
{
	uint32_t at = srv_slots(2);

	ID3D12Device_CreateShaderResourceView(g_dev, res, vd,
					      vis_srv_cpu(at + slot));
	return vis_srv_gpu(at);
}

/*
 * One quad into the bound target: rect in pixels of a w x h target, uv the
 * source rectangle (0-1). Every list state it touches is set again by the
 * next draw.
 */
static void util_quad(int ps, DXGI_FORMAT fmt, uint32_t samples, uint32_t w,
		      uint32_t h, const float rect[4], const float uv[4],
		      const float color[4], float z,
		      const D3D12_GPU_DESCRIPTOR_HANDLE *tab, int linear)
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
	PsoKey k;
	Up c;
	int over = ps == U_OVER;

	if (over)
		ps = U_BLIT;
	memset(&k, 0, sizeof(k));
	k.vs = U_VS, k.ps = (uint64_t)ps;
	k.b.mask[0] = 15, k.b.src = k.b.src_a = 2, k.b.dst = k.b.dst_a = 1;
	k.b.op = k.b.op_a = 1;
	if (over)
		k.b.blend = 1, k.b.src = 5, k.b.dst = 6;
	k.d.zf = 8;
	k.r.cull = 1;
	k.topo = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
	k.nrt = 1, k.samples = (uint8_t)samples;
	k.rtv[0] = fmt;
	ID3D12PipelineState *pso = pso_get(&k, g_util[U_VS], g_util[ps], NULL);

	if (!pso || !up_alloc(sizeof(u), 256, &c))
		return;
	memcpy(c.cpu, u, sizeof(u));
	D3D12_VIEWPORT vp = { 0, 0, (float)w, (float)h, 0, 1 };
	D3D12_RECT sc = { 0, 0, (LONG)w, (LONG)h };

	ID3D12GraphicsCommandList_SetPipelineState(g_list, pso);
	ID3D12GraphicsCommandList_IASetPrimitiveTopology(
		g_list, D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
	ID3D12GraphicsCommandList_RSSetViewports(g_list, 1, &vp);
	ID3D12GraphicsCommandList_RSSetScissorRects(g_list, 1, &sc);
	ID3D12GraphicsCommandList_SetGraphicsRootConstantBufferView(
		g_list, RP_CB_VS, c.gpu);
	if (tab) {
		ID3D12GraphicsCommandList_SetGraphicsRootDescriptorTable(
			g_list, RP_PS_SRV, *tab);
		ID3D12GraphicsCommandList_SetGraphicsRootDescriptorTable(
			g_list, RP_PS_SAMP, g_util_samp[linear ? 1 : 0]);
	}
	flush_barriers();
	ID3D12GraphicsCommandList_DrawInstanced(g_list, 4, 1, 0, 0);
	g_b.valid = 0;
	g_b.cb_set[RP_CB_VS] = 0;
}

/* Binds one colour target for a utility quad, in place of the game's. */
static void util_target(G9Tex *t, uint32_t face, uint32_t level)
{
	D3D12_CPU_DESCRIPTOR_HANDLE v = rtv_of(t, face, level, 0);

	tex_state(t, D3D12_RESOURCE_STATE_RENDER_TARGET);
	ID3D12GraphicsCommandList_OMSetRenderTargets(g_list, 1, &v, FALSE,
						     NULL);
	g_targets_dirty = 1;
}

void g9_tex_gen_mips(G9Tex *t)
{
	if (!t || !t->mips)
		return;
	ensure_room(2 * t->layers * t->levels, 0);
	tex_state(t, SRV_STATE);
	flush_barriers();
	for (uint32_t f = 0; f < t->layers; ++f)
		for (uint32_t l = 1; l < t->levels; ++l) {
			uint32_t w, h, d, sub = subres(t, f, l);
			int cube = t->type == G9_TEX_CUBE;
			D3D12_SHADER_RESOURCE_VIEW_DESC vd;
			D3D12_CPU_DESCRIPTOR_HANDLE rtv = rtv_of(t, f, l, 0);

			level_dims(t, l, &w, &h, &d);
			level_srv_desc(t, f, l - 1, &vd);
			D3D12_GPU_DESCRIPTOR_HANDLE tab =
				util_srv(t->res, &vd, cube ? 1 : 0);
			float rect[4] = { 0, 0, (float)w, (float)h };

			barrier(t->res, sub, SRV_STATE,
				D3D12_RESOURCE_STATE_RENDER_TARGET);
			ID3D12GraphicsCommandList_OMSetRenderTargets(
				g_list, 1, &rtv, FALSE, NULL);
			util_quad(cube ? U_BLIT_ARR : U_BLIT, t->f.rtv, 1, w, h,
				  rect, NULL, NULL, 0, &tab, 1);
			barrier(t->res, sub, D3D12_RESOURCE_STATE_RENDER_TARGET,
				SRV_STATE);
			flush_barriers();
		}
	g_targets_dirty = 1;
}

/* --- clears ------------------------------------------------------------- */
void g9_clear(uint32_t nrects, const int32_t *rects, uint32_t flags,
	      uint32_t color, float z, uint32_t stencil, const G9Viewport *vp,
	      const int32_t *scissor)
{
	PROF(P_CLEAR);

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
	D3D12_RECT one_r, *rs = NULL;
	UINT nr = 0;

	if (!whole) {
		/* the rectangles inside the viewport, scissor and target */
		int32_t one[4] = { (int32_t)vp->x, (int32_t)vp->y,
				   (int32_t)(vp->x + vp->w),
				   (int32_t)(vp->y + vp->h) };
		const int32_t *in = nrects ? rects : one;
		uint32_t n = nrects ? nrects : 1;

		rs = n > 1 ? malloc(n * sizeof(*rs)) : &one_r;
		if (!rs)
			return;
		for (uint32_t i = 0; i < n; ++i) {
			int32_t l = in[4 * i], t = in[4 * i + 1],
				r = in[4 * i + 2], b = in[4 * i + 3];

			l = l > one[0] ? l : one[0];
			t = t > one[1] ? t : one[1];
			r = r < one[2] ? r : one[2];
			b = b < one[3] ? b : one[3];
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
			rs[nr].left = l, rs[nr].top = t;
			rs[nr].right = r, rs[nr].bottom = b;
			nr++;
		}
		if (!nr) {
			if (rs != &one_r)
				free(rs);
			return;
		}
	}
	bind_targets(0, 0);
	flush_barriers();
	if (flags & 1)
		for (int i = 0; i < G9_MAX_RT; ++i)
			if (g_rt[i])
				ID3D12GraphicsCommandList_ClearRenderTargetView(
					g_list,
					rtv_of(g_rt[i], g_rt_face[i],
					       g_rt_level[i], 0),
					col, nr, rs);
	if ((flags & 6) && g_ds)
		ID3D12GraphicsCommandList_ClearDepthStencilView(
			g_list, dsv_of(g_ds, 0),
			((flags & 2) ? D3D12_CLEAR_FLAG_DEPTH : 0) |
				((flags & 4) ? D3D12_CLEAR_FLAG_STENCIL : 0),
			z, (UINT8)stencil, nr, rs);
	if (rs && rs != &one_r)
		free(rs);
}

/* --- StretchRect and ColorFill ------------------------------------------ */
void g9_stretch(G9Tex *src, uint32_t sface, uint32_t slevel,
		const int32_t sr[4], G9Tex *dst, uint32_t dface,
		uint32_t dlevel, const int32_t dr[4], int linear)
{
	PROF(P_STRETCH);

	if (!src || !dst || !g_dev || slevel >= src->levels ||
	    dlevel >= dst->levels)
		return;
	ensure_room(2, 0);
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
	int whole = !s[0] && !s[1] && !d[0] && !d[1] && s[2] == (int32_t)sw &&
		    s[3] == (int32_t)sh && sw == dw && sh == dh;
	/*
	 * Multisampled surfaces copy only whole and only to their like.
	 * Anything else reads the source's resolve, and a multisampled
	 * destination is drawn into.
	 */
	if (src->samples > 1 || dst->samples > 1) {
		if (src->samples == dst->samples && same_size &&
		    src->f.res == dst->f.res && whole) {
			tex_state(src, D3D12_RESOURCE_STATE_COPY_SOURCE);
			tex_state(dst, D3D12_RESOURCE_STATE_COPY_DEST);
			flush_barriers();
			ID3D12GraphicsCommandList_CopyResource(g_list, dst->res,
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
			/* depth copies are whole resources only */
			if (!whole || src->levels != dst->levels ||
			    src->type != dst->type)
				return;
			tex_state(src, D3D12_RESOURCE_STATE_COPY_SOURCE);
			tex_state(dst, D3D12_RESOURCE_STATE_COPY_DEST);
			flush_barriers();
			ID3D12GraphicsCommandList_CopyResource(g_list, dst->res,
							       src->res);
			return;
		}
		D3D12_TEXTURE_COPY_LOCATION dl, sl;
		D3D12_BOX box = { (UINT)s[0], (UINT)s[1], 0,
				  (UINT)s[2], (UINT)s[3], 1 };

		memset(&dl, 0, sizeof(dl));
		dl.pResource = dst->res;
		dl.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
		dl.SubresourceIndex = subres(dst, dface, dlevel);
		memset(&sl, 0, sizeof(sl));
		sl.pResource = src->res;
		sl.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
		sl.SubresourceIndex = subres(src, sface, slevel);
		tex_state(src, D3D12_RESOURCE_STATE_COPY_SOURCE);
		tex_state(dst, D3D12_RESOURCE_STATE_COPY_DEST);
		flush_barriers();
		ID3D12GraphicsCommandList_CopyTextureRegion(
			g_list, &dl, (UINT)d[0], (UINT)d[1], 0, &sl, &box);
		return;
	}
	/* one texture cannot be read and drawn into as a whole */
	if (src->f.depth || dst->f.depth || src->f.block || !dst->f.rtv ||
	    !dst->rt_ok || src->type == G9_TEX_3D || src == dst) {
		static int told;

		if (!told++)
			rt_log("[d3d12] StretchRect from format %08x to %08x: not drawn\n",
			       src->fmt, dst->fmt);
		return;
	}
	/* scaled or converted: a quad sampling a view of the one level */
	D3D12_SHADER_RESOURCE_VIEW_DESC vd;
	int cube = src->type == G9_TEX_CUBE;

	level_srv_desc(src, sface, slevel, &vd);
	tex_state(src, SRV_STATE);
	D3D12_GPU_DESCRIPTOR_HANDLE tab = util_srv(src->res, &vd, cube ? 1 : 0);
	float rect[4] = { (float)d[0], (float)d[1], (float)d[2], (float)d[3] };
	float uv[4] = { (float)s[0] / sw, (float)s[1] / sh, (float)s[2] / sw,
			(float)s[3] / sh };

	util_target(dst, dface, dlevel);
	util_quad(cube ? U_BLIT_ARR : U_BLIT, dst->f.rtv, dst->samples, dw, dh,
		  rect, uv, NULL, 0, &tab, linear);
}

void g9_fill(G9Tex *t, uint32_t face, uint32_t level, const int32_t rect[4],
	     uint32_t color)
{
	PROF(P_CLEAR);

	if (!t || !g_dev || t->f.depth || level >= t->levels)
		return;
	uint32_t w, h, d;

	level_dims(t, level, &w, &h, &d);
	D3D12_RECT r = { 0, 0, (LONG)w, (LONG)h };

	if (rect) {
		r.left = rect[0] > 0 ? rect[0] : 0;
		r.top = rect[1] > 0 ? rect[1] : 0;
		r.right = rect[2] < (int32_t)w ? rect[2] : (int32_t)w;
		r.bottom = rect[3] < (int32_t)h ? rect[3] : (int32_t)h;
		if (r.right <= r.left || r.bottom <= r.top)
			return;
	}
	if (!t->rt_ok || !t->f.rtv) {
		/* a plain texture: 32-bit formats are written as data */
		uint32_t rw = r.right - r.left, rh = r.bottom - r.top;
		uint32_t px = color;
		uint32_t *buf;

		if (t->f.conv || t->f.block || t->f.texel != 4)
			return;
		if (t->fmt == F_A8B8G8R8 || t->fmt == F_X8B8G8R8)
			px = (color & 0xFF00FF00u) | ((color >> 16) & 255) |
			     ((color & 255) << 16);
		buf = malloc((size_t)rw * rh * 4);
		if (!buf)
			return;
		for (size_t i = 0; i < (size_t)rw * rh; ++i)
			buf[i] = px;
		g9_tex_upload(t, face, level, r.left, r.top, 0, rw, rh, 1, buf,
			      rw * 4, rw * rh * 4);
		free(buf);
		return;
	}
	float col[4] = { ((color >> 16) & 255) / 255.0f,
			 ((color >> 8) & 255) / 255.0f, (color & 255) / 255.0f,
			 (color >> 24) / 255.0f };

	tex_state(t, D3D12_RESOURCE_STATE_RENDER_TARGET);
	flush_barriers();
	ID3D12GraphicsCommandList_ClearRenderTargetView(
		g_list, rtv_of(t, face, level, 0), col, 1, &r);
}

/* --- draws -------------------------------------------------------------- */
static uint64_t g_n_draws, g_n_state, g_n_const;

/* constants for a stage, uploaded when they changed */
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
	if (g_b.cserial[kind] != g_serial || g_b.clen[kind] != total ||
	    memcmp(g_b.cache[kind], buf, total)) {
		Up u;

		if (!up_alloc(total, 256, &u))
			return;
		memcpy(u.cpu, buf, total);
		memcpy(g_b.cache[kind], buf, total);
		g_b.clen[kind] = total;
		g_b.cserial[kind] = g_serial;
		g_b.cb[kind] = u.gpu;
		g_b.cb_set[kind] = 0;
		g_n_const++;
	}
	if (!g_b.cb_set[kind]) {
		ID3D12GraphicsCommandList_SetGraphicsRootConstantBufferView(
			g_list, kind, g_b.cb[kind]);
		g_b.cb_set[kind] = 1;
	}
}

/* Where the i-th index of a list comes from: a fan's (prim 6) or the same */
static uint32_t list_at(uint32_t prim, uint32_t i)
{
	if (prim != 6)
		return i;
	return i % 3 == 0 ? 0 : i / 3 + i % 3;
}

static uint32_t index_at(const uint8_t *src, uint32_t isz, uint32_t i)
{
	if (isz == 2)
		return ((const uint16_t *)src)[i];
	return ((const uint32_t *)src)[i];
}

static int topo_type(int topo)
{
	return topo == 1 ? D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT :
	       topo <= 3 ? D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE :
			   D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
}

void g9_draw(const G9Draw *d)
{
	PROF(P_DRAW);

	if (!g_dev || !d->vs || !d->ps || !d->count || !d->vp.w || !d->vp.h)
		return;
	ensure_room(G9_PS_SAMPLERS + G9_VS_SAMPLERS,
		    G9_PS_SAMPLERS + G9_VS_SAMPLERS);
	const SmInfo *vi = &d->vs->info, *pi = &d->ps->info;
	SmOpts vo, po;
	PsoKey k;
	uint32_t streams = 0, need_def = 0;

	memset(&vo, 0, sizeof(vo));
	memset(&po, 0, sizeof(po));
	memset(&k, 0, sizeof(k));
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

		k.attr[reg].used = 1;
		if (e && e->stream < G9_MAX_STREAMS &&
		    d->stream[e->stream].stride && f) {
			vo.attr_int[reg] = is_int;
			streams |= 1u << e->stream;
			k.attr[reg].fmt = (uint16_t)f;
			k.attr[reg].slot = e->stream;
			k.attr[reg].offset = e->offset;
			if (d->stream[e->stream].freq & 0x80000000u)
				k.attr[reg].inst = 1;
		} else {
			k.attr[reg].fmt = DXGI_FORMAT_R32G32B32A32_FLOAT;
			k.attr[reg].slot = G9_MAX_STREAMS;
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

	if (!vv || !pv)
		return;

	/* states */
	if (d->rs.blend) {
		k.b.blend = 1, k.b.src = d->rs.src, k.b.dst = d->rs.dst;
		k.b.op = d->rs.op;
		if (d->rs.sep_alpha)
			k.b.src_a = d->rs.src_a, k.b.dst_a = d->rs.dst_a,
			k.b.op_a = d->rs.op_a;
		else
			k.b.src_a = d->rs.src, k.b.dst_a = d->rs.dst,
			k.b.op_a = d->rs.op;
		/* BOTHSRCALPHA and BOTHINVSRCALPHA set the destination too */
		if (d->rs.src == 12 || d->rs.src == 13) {
			k.b.dst = d->rs.src == 12 ? 6 : 5;
			if (!d->rs.sep_alpha)
				k.b.dst_a = k.b.dst;
		}
	} else {
		k.b.src = k.b.src_a = 2, k.b.dst = k.b.dst_a = 1;
		k.b.op = k.b.op_a = 1;
	}
	for (int i = 0; i < G9_MAX_RT; ++i)
		k.b.mask[i] = g_rt[i] ? d->rs.write_mask[i] : 0;
	k.b.a2c = (uint8_t)a2c;
	k.d.z = g_ds && d->rs.zenable;
	k.d.zw = k.d.z && d->rs.zwrite && !ro;
	k.d.zf = k.d.z ? d->rs.zfunc : 8;
	k.d.st = g_ds && g_ds->f.stencil && d->rs.stencil;
	if (k.d.st) {
		k.d.two = d->rs.two_sided;
		k.d.sread = d->rs.sread, k.d.swrite = ro ? 0 : d->rs.swrite;
		k.d.f[0] = d->rs.sfail, k.d.f[1] = d->rs.szfail;
		k.d.f[2] = d->rs.spass, k.d.f[3] = d->rs.sfunc;
		if (k.d.two)
			k.d.cf[0] = d->rs.ccw_sfail,
			k.d.cf[1] = d->rs.ccw_szfail,
			k.d.cf[2] = d->rs.ccw_spass,
			k.d.cf[3] = d->rs.ccw_sfunc;
	}
	k.r.cull = d->rs.cull;
	k.r.fill = d->rs.fill == 2;
	if (g_ds && (d->rs.depth_bias != 0 || d->rs.slope_bias != 0)) {
		k.r.bias = (int32_t)lrintf(d->rs.depth_bias *
					   dx_bias_scale(g_ds->f.rtv));
		k.r.slope = d->rs.slope_bias;
	}

	/* targets */
	bind_targets(d->rs.srgb_write, ro);
	uint32_t tw, th;

	target_size(&tw, &th);
	uint32_t n;
	int topo = dx_topology(d->prim, d->count, &n);

	k.vs = vv->id, k.ps = pv->id;
	k.topo = (uint8_t)topo_type(topo);
	k.nrt = (uint8_t)g_tn, k.samples = (uint8_t)g_tsamples;
	for (uint32_t i = 0; i < g_tn; ++i)
		k.rtv[i] = g_tfmt[i];
	k.dsv = g_tdsv;
	ID3D12PipelineState *pso = pso_get(&k, vv->code, pv->code, vi);

	if (!pso)
		return;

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

	put_consts(RP_CB_VS, vparts, vsizes, 3, 4416);
	put_consts(RP_CB_PS, pparts, psizes, 3, 3904);
	put_consts(RP_CB_AUX, aparts, asizes, 1, sizeof(aux));

	/* vertices */
	D3D12_VERTEX_BUFFER_VIEW vbv[G9_MAX_STREAMS + 1];

	memset(vbv, 0, sizeof(vbv));
	for (uint32_t s = 0; s < G9_MAX_STREAMS; ++s) {
		if (!(streams & (1u << s)))
			continue;
		const G9Stream *st = &d->stream[s];

		vbv[s].StrideInBytes = st->stride;
		if (st->buf) {
			if (st->offset >= st->buf->size)
				return;
			buf_state(st->buf, VB_STATE);
			vbv[s].BufferLocation = st->buf->gpu + st->offset;
			vbv[s].SizeInBytes = st->buf->size - st->offset;
		} else if (st->data) {
			Up u;

			if (!up_alloc(st->size, 16, &u))
				return;
			memcpy(u.cpu, st->data, st->size);
			vbv[s].BufferLocation = u.gpu;
			vbv[s].SizeInBytes = st->size;
		} else {
			return;
		}
	}
	if (need_def) {
		vbv[G9_MAX_STREAMS].BufferLocation =
			ID3D12Resource_GetGPUVirtualAddress(g_default_attr);
		vbv[G9_MAX_STREAMS].SizeInBytes = 16;
	}

	/* indices */
	D3D12_INDEX_BUFFER_VIEW ibv;
	int indexed = 0;
	UINT first = d->first;

	memset(&ibv, 0, sizeof(ibv));
	if (d->index_size || d->prim == 6) {
		uint32_t isz = d->index_size;

		indexed = 1;
		if (isz && d->prim != 6 && d->ibuf && !(d->ibuf_offset % isz)) {
			if (d->ibuf_offset >= d->ibuf->size)
				return;
			buf_state(d->ibuf, VB_STATE);
			ibv.BufferLocation = d->ibuf->gpu + d->ibuf_offset;
			ibv.SizeInBytes = d->ibuf->size - d->ibuf_offset;
			ibv.Format = isz == 2 ? DXGI_FORMAT_R16_UINT :
						DXGI_FORMAT_R32_UINT;
		} else {
			/* fans become lists; client indices are copied */
			const uint8_t *src = d->idata;
			Up u;

			if ((isz && !src) || !up_alloc((uint64_t)n * 4, 16, &u))
				return;
			uint32_t *out = (uint32_t *)u.cpu;

			for (uint32_t i = 0; i < n; ++i) {
				uint32_t at = d->first + list_at(d->prim, i);

				out[i] = isz ? index_at(src, isz, at) : at;
			}
			ibv.BufferLocation = u.gpu;
			ibv.SizeInBytes = n * 4;
			ibv.Format = DXGI_FORMAT_R32_UINT;
			first = 0;
		}
	}

	/* textures and samplers */
	uint32_t srv[2][16], samp[2][16], nt[2] = { 0, 0 };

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
		uint32_t v = 0;

		if (t && t->type == want && (!t->f.depth || cmp || dep)) {
			v = d->samp[b].srgb && t->srv_srgb ? t->srv_srgb :
							     t->srv;
			/* a bound target cannot be sampled */
			for (int i = 0; i < G9_MAX_RT; ++i)
				if (g_rt[i] == t)
					v = 0;
			if (t == g_ds && !ro)
				v = 0;
			/* the bound depth buffer already reads as one */
			if (v && t != g_ds)
				tex_state(t, SRV_STATE);
		}
		if (!v)
			v = g_dummy[want == G9_TEX_CUBE ? 1 :
				    want == G9_TEX_3D   ? 2 :
							  0]->srv;
		/* gaps below this slot hold a stand-in */
		for (uint32_t g = nt[vs]; g < s; ++g)
			srv[vs][g] = g_dummy[0]->srv, samp[vs][g] = g_point_id;
		srv[vs][s] = v;
		samp[vs][s] = sampler_id(&d->samp[b], cmp);
		if (!samp[vs][s])
			samp[vs][s] = g_point_id;
		nt[vs] = s + 1;
	}

	/* the rest of the pipeline, where it changed */
	if (!g_b.valid || pso != g_b.pso) {
		ID3D12GraphicsCommandList_SetPipelineState(g_list, pso);
		g_b.pso = pso, g_n_state++;
	}
	for (int st = 0; st < 2; ++st) {
		if (!nt[st])
			continue;
		set_table(st ? RP_VS_SRV : RP_PS_SRV,
			  srv_table(st, srv[st], nt[st]));
		set_table(st ? RP_VS_SAMP : RP_PS_SAMP,
			  samp_table(st, samp[st], nt[st]));
	}
	if (!g_b.valid || d->rs.blend_factor != g_b.bf) {
		uint32_t c = d->rs.blend_factor;
		float f[4] = { ((c >> 16) & 255) / 255.0f,
			       ((c >> 8) & 255) / 255.0f, (c & 255) / 255.0f,
			       (c >> 24) / 255.0f };

		ID3D12GraphicsCommandList_OMSetBlendFactor(g_list, f);
		g_b.bf = c;
	}
	if (!g_b.valid || (d->rs.stencil_ref & 255) != g_b.sref) {
		ID3D12GraphicsCommandList_OMSetStencilRef(
			g_list, d->rs.stencil_ref & 255);
		g_b.sref = d->rs.stencil_ref & 255;
	}
	if (!g_b.valid || (uint32_t)topo != g_b.topo) {
		ID3D12GraphicsCommandList_IASetPrimitiveTopology(g_list, topo);
		g_b.topo = topo;
	}
	if (!g_b.valid || memcmp(vbv, g_b.vbv, sizeof(vbv))) {
		ID3D12GraphicsCommandList_IASetVertexBuffers(
			g_list, 0, G9_MAX_STREAMS + 1, vbv);
		memcpy(g_b.vbv, vbv, sizeof(vbv));
	}
	if (indexed && (!g_b.valid || memcmp(&ibv, &g_b.ibv, sizeof(ibv)))) {
		ID3D12GraphicsCommandList_IASetIndexBuffer(g_list, &ibv);
		g_b.ibv = ibv;
	}
	D3D12_VIEWPORT vp = { (float)d->vp.x, (float)d->vp.y, vw, vh,
			      d->vp.minz, d->vp.maxz };

	set_viewport(&vp);
	D3D12_RECT sc = { 0, 0, (LONG)tw, (LONG)th };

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

	flush_barriers();
	if (indexed)
		ID3D12GraphicsCommandList_DrawIndexedInstanced(
			g_list, n, inst, first,
			d->index_size ? d->base_vertex : 0, 0);
	else
		ID3D12GraphicsCommandList_DrawInstanced(g_list, n, inst,
							d->first, 0);
	g_n_draws++;
}

/* --- present ------------------------------------------------------------ */
static void swap_views(void)
{
	for (UINT i = 0; i < NBUF; ++i) {
		if (FAILED(IDXGISwapChain3_GetBuffer(g_swap, i,
						     &IID_ID3D12Resource,
						     (void **)&g_sbuf[i])))
			continue;
		if (!g_srtv[i])
			g_srtv[i] = desc_new(&g_rtvp);
		ID3D12Device_CreateRenderTargetView(g_dev, g_sbuf[i], NULL,
						    desc_cpu(&g_rtvp,
							     g_srtv[i]));
	}
}

static void swap_resize(uint32_t w, uint32_t h)
{
	if (!g_swap || (w == g_swap_w && h == g_swap_h) || !w || !h)
		return;
	flush_wait();
	for (UINT i = 0; i < NBUF; ++i)
		if (g_sbuf[i])
			ID3D12Resource_Release(g_sbuf[i]), g_sbuf[i] = NULL;
	HRESULT hr = IDXGISwapChain3_ResizeBuffers(
		g_swap, NBUF, w, h, DXGI_FORMAT_UNKNOWN, g_swap_flags);
	if (FAILED(hr))
		rt_log("[d3d12] resize to %ux%u: %08lx\n", w, h,
		       (unsigned long)hr);
	g_swap_w = w, g_swap_h = h;
	swap_views();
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
	rt_log("[d3d12] %.1f fps; frame ms p50 %.1f p95 %.1f p99 %.1f max %.1f; per frame: %.0f draws, %.0f pipeline changes, %.0f constant uploads, present wait %.2f ms; shaders compiled %u, from disk %u; pipelines %u, from disk %u; spares used %u, new %u, %.0f MB kept\n",
	       last ? 600e9 / (double)(now - last) : 0.0, ft[300] / 1e3,
	       ft[570] / 1e3, ft[594] / 1e3, ft[599] / 1e3, g_n_draws / 600.0,
	       g_n_state / 600.0, g_n_const / 600.0, present / 6e8,
	       g_compiles, g_cache_hits, g_pso_c.n, (unsigned)g_lib_hits,
	       g_spare_hits, g_spare_misses, g_spare_bytes / 1048576.0);
	g_spare_hits = g_spare_misses = 0;
	line[0] = 0;
	for (int k = 0; k < P_N; ++k)
		if (g_pn[k])
			at += snprintf(line + at, sizeof(line) - at,
				       " %s %.2f ms (%.0f)", g_pname[k],
				       g_pt[k] / 6e8, g_pn[k] / 600.0);
	rt_log("[d3d12] ms per frame (calls):%s; gpu %.2f ms\n", line,
	       g_gpu_n ? g_gpu_ns / 1e6 / g_gpu_n : 0.0);
	g_gpu_ns = g_gpu_n = 0;
	memset(g_pt, 0, sizeof(g_pt));
	memset(g_pn, 0, sizeof(g_pn));
	last = now, present = 0;
	g_n_draws = g_n_state = g_n_const = 0;
}

/*
 * The FPS counter (gfx9_fps.h), at the top left of the picture at (x, y),
 * drawn into rtv. An upload may submit the list, so rtv is bound after it.
 */
static void draw_fps(D3D12_CPU_DESCRIPTOR_HANDLE rtv, float x, float y,
		     float h)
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
	D3D12_SHADER_RESOURCE_VIEW_DESC vd;

	tex_state(tex, SRV_STATE);
	flush_barriers();
	level_srv_desc(tex, 0, 0, &vd);
	D3D12_GPU_DESCRIPTOR_HANDLE tab = util_srv(tex->res, &vd, 0);

	ID3D12GraphicsCommandList_OMSetRenderTargets(g_list, 1, &rtv, FALSE,
						     NULL);
	util_quad(U_OVER, DXGI_FORMAT_B8G8R8A8_UNORM, 1, g_swap_w, g_swap_h,
		  rect, uv, NULL, 0, &tab, 0);
}

void g9_present(G9Tex *bb)
{
	PROF(P_PRESENT);

	if (!g_dev || !g_swap)
		return;
	int w = 0, h = 0;

	SDL_GetWindowSizeInPixels(g_win, &w, &h);
	if (w > 0 && h > 0)
		swap_resize((uint32_t)w, (uint32_t)h);
	ensure_room(3, 0);
	if (bb && bb->samples > 1)
		bb = resolve(bb);
	UINT bi = IDXGISwapChain3_GetCurrentBackBufferIndex(g_swap);
	ID3D12Resource *sb = g_sbuf[bi];
	D3D12_CPU_DESCRIPTOR_HANDLE rtv = desc_cpu(&g_rtvp, g_srtv[bi]);
	float black[4] = { 0, 0, 0, 1 };

	barrier(sb, ALL_SUB, D3D12_RESOURCE_STATE_PRESENT,
		D3D12_RESOURCE_STATE_RENDER_TARGET);
	if (bb && bb->srv) {
		/* scaled to the window, aspect kept; 1:1 is exact */
		float s = fminf((float)g_swap_w / bb->w,
				(float)g_swap_h / bb->h);
		float qw = bb->w * s, qh = bb->h * s;
		float x0 = floorf((g_swap_w - qw) / 2),
		      y0 = floorf((g_swap_h - qh) / 2);
		float rect[4] = { x0, y0, x0 + qw, y0 + qh };
		int exact = qw == (float)bb->w && qh == (float)bb->h;
		D3D12_SHADER_RESOURCE_VIEW_DESC vd;

		tex_state(bb, SRV_STATE);
		flush_barriers();
		if (qw != (float)g_swap_w || qh != (float)g_swap_h)
			ID3D12GraphicsCommandList_ClearRenderTargetView(
				g_list, rtv, black, 0, NULL);
		level_srv_desc(bb, 0, 0, &vd);
		D3D12_GPU_DESCRIPTOR_HANDLE tab = util_srv(bb->res, &vd, 0);

		ID3D12GraphicsCommandList_OMSetRenderTargets(g_list, 1, &rtv,
							     FALSE, NULL);
		g_targets_dirty = 1;
		util_quad(U_OPAQUE, DXGI_FORMAT_B8G8R8A8_UNORM, 1, g_swap_w,
			  g_swap_h, rect, NULL, NULL, 0, &tab, !exact);
		if (fps_enabled())
			draw_fps(rtv, x0, y0, qh);
	} else {
		flush_barriers();
		ID3D12GraphicsCommandList_ClearRenderTargetView(g_list, rtv,
								black, 0, NULL);
	}
	barrier(sb, ALL_SUB, D3D12_RESOURCE_STATE_RENDER_TARGET,
		D3D12_RESOURCE_STATE_PRESENT);
	if (g_qheap && g_fr[g_fi].timed == 1) {
		ID3D12GraphicsCommandList_EndQuery(g_list, g_qheap,
						   D3D12_QUERY_TYPE_TIMESTAMP,
						   2 * g_fi + 1);
		ID3D12GraphicsCommandList_ResolveQueryData(
			g_list, g_qheap, D3D12_QUERY_TYPE_TIMESTAMP, 2 * g_fi,
			2, g_qread, 2 * g_fi * sizeof(UINT64));
		g_fr[g_fi].timed = 2;
	}
	submit();
	UINT flags = !g_vsync && g_tearing ? DXGI_PRESENT_ALLOW_TEARING : 0;
	uint64_t t0 = rt_monotonic_ns();
	HRESULT hr = IDXGISwapChain3_Present(
		g_swap, g_vsync ? dx_pace_interval(&g_pace) : 0, flags);

	if (g_ndead_ids >= 64)
		pso_sweep();
	static uint32_t frames_unsaved;

	if (++frames_unsaved >= 600) {
		frames_unsaved = 0;
		lib_save();
	}
	frame_next();
	if (g_wait_obj)
		WaitForSingleObjectEx(g_wait_obj, 1000, TRUE);
	if (hr == DXGI_ERROR_DEVICE_REMOVED || hr == DXGI_ERROR_DEVICE_RESET) {
		static int told;
		HRESULT why = ID3D12Device_GetDeviceRemovedReason(g_dev);

		if (!told++)
			rt_log("[d3d12] device removed: %08lx\n",
			       (unsigned long)why);
	}
	if (g_debug)
		log_debug_messages();
	dx_pace_frame(&g_pace, (IDXGISwapChain *)g_swap);
	if (g_prof)
		prof_frame(rt_monotonic_ns() - t0);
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

	if (g_dev)
		flush_wait();
}

uint64_t g9_pace_refresh_ns(void)
{
	return dx_pace_refresh_ns(&g_pace);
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
	return (fmt_support(f) & need) == need;
}

static int root_init(void)
{
	const D3D12_DESCRIPTOR_RANGE_TYPE srv = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
	const D3D12_DESCRIPTOR_RANGE_TYPE smp =
		D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER;
	D3D12_DESCRIPTOR_RANGE r[4] = {
		{ srv, G9_PS_SAMPLERS, 0, 0, 0 },
		{ smp, G9_PS_SAMPLERS, 0, 0, 0 },
		{ srv, G9_VS_SAMPLERS, 0, 0, 0 },
		{ smp, G9_VS_SAMPLERS, 0, 0, 0 },
	};
	D3D12_ROOT_PARAMETER p[RP_N];
	D3D12_ROOT_SIGNATURE_DESC d;
	ID3DBlob *b = NULL, *e = NULL;

	memset(p, 0, sizeof(p));
	/* b0 is the vertex constants and the utility shaders' constants */
	for (int i = RP_CB_VS; i <= RP_CB_AUX; ++i) {
		p[i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
		p[i].Descriptor.ShaderRegister = i;
		p[i].ShaderVisibility = i == RP_CB_PS ?
						D3D12_SHADER_VISIBILITY_PIXEL :
						D3D12_SHADER_VISIBILITY_ALL;
	}
	for (int i = 0; i < 4; ++i) {
		D3D12_ROOT_PARAMETER *q = &p[RP_PS_SRV + i];

		q->ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
		q->DescriptorTable.NumDescriptorRanges = 1;
		q->DescriptorTable.pDescriptorRanges = &r[i];
		q->ShaderVisibility = i < 2 ? D3D12_SHADER_VISIBILITY_PIXEL :
					      D3D12_SHADER_VISIBILITY_VERTEX;
	}
	memset(&d, 0, sizeof(d));
	d.NumParameters = RP_N;
	d.pParameters = p;
	d.Flags = D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;
	if (FAILED(D3D12SerializeRootSignature(
		    &d, D3D_ROOT_SIGNATURE_VERSION_1_0, &b, &e))) {
		rt_log("[d3d12] root signature: %s\n",
		       e ? (const char *)ID3D10Blob_GetBufferPointer(e) : "?");
		if (e)
			ID3D10Blob_Release(e);
		return 0;
	}
	HRESULT hr = ID3D12Device_CreateRootSignature(
		g_dev, 0, ID3D10Blob_GetBufferPointer(b),
		ID3D10Blob_GetBufferSize(b), &IID_ID3D12RootSignature,
		(void **)&g_root);

	ID3D10Blob_Release(b);
	return SUCCEEDED(hr);
}

static int heaps_init(void)
{
	pool_init(&g_srvp, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
	pool_init(&g_rtvp, D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
	pool_init(&g_dsvp, D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
	pool_init(&g_sampp, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);
	g_vis_srv = heap_new(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
			     NF * SRV_SEG, 1);
	g_vis_samp = heap_new(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, SAMP_HEAP, 1);
	if (!g_vis_srv || !g_vis_samp)
		return 0;
	g_vis_srv_cpu = heap_cpu(g_vis_srv);
	g_vis_srv_gpu = heap_gpu(g_vis_srv);
	g_vis_samp_cpu = heap_cpu(g_vis_samp);
	g_vis_samp_gpu = heap_gpu(g_vis_samp);
	return 1;
}

static void timing_init(void)
{
	D3D12_QUERY_HEAP_DESC qd = { D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 2 * NF,
				     0 };
	D3D12_RANGE all = { 0, 2 * NF * sizeof(UINT64) };

	if (FAILED(ID3D12CommandQueue_GetTimestampFrequency(g_queue,
							    &g_ts_freq)) ||
	    FAILED(ID3D12Device_CreateQueryHeap(g_dev, &qd,
						&IID_ID3D12QueryHeap,
						(void **)&g_qheap)))
		return;
	g_qread = buffer_new(D3D12_HEAP_TYPE_READBACK,
			     2 * NF * sizeof(UINT64),
			     D3D12_RESOURCE_STATE_COPY_DEST);
	if (!g_qread ||
	    FAILED(ID3D12Resource_Map(g_qread, 0, &all, (void **)&g_qmap))) {
		ID3D12QueryHeap_Release(g_qheap);
		g_qheap = NULL;
		g_qmap = NULL;
	}
}

static int swap_init(IDXGIFactory4 *fac)
{
	IDXGIFactory5 *f5 = NULL;
	BOOL tear = FALSE;
	int w = 0, h = 0;
	DXGI_SWAP_CHAIN_DESC1 sd;
	IDXGISwapChain1 *sc1 = NULL;
	IDXGISwapChain2 *sc2 = NULL;

	if (SUCCEEDED(IDXGIFactory4_QueryInterface(fac, &IID_IDXGIFactory5,
						   (void **)&f5))) {
		IDXGIFactory5_CheckFeatureSupport(
			f5, DXGI_FEATURE_PRESENT_ALLOW_TEARING, &tear,
			sizeof(tear));
		IDXGIFactory5_Release(f5);
	}
	g_tearing = tear;
	SDL_GetWindowSizeInPixels(g_win, &w, &h);
	g_swap_w = w > 0 ? (uint32_t)w : 1, g_swap_h = h > 0 ? (uint32_t)h : 1;
	g_swap_flags = DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT |
		       (g_tearing ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0);
	memset(&sd, 0, sizeof(sd));
	sd.Width = g_swap_w, sd.Height = g_swap_h;
	sd.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
	sd.SampleDesc.Count = 1;
	sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
	sd.BufferCount = NBUF;
	sd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
	sd.AlphaMode = DXGI_ALPHA_MODE_IGNORE;
	sd.Flags = g_swap_flags;
	HRESULT hr = IDXGIFactory4_CreateSwapChainForHwnd(
		fac, (IUnknown *)g_queue, g_hwnd, &sd, NULL, NULL, &sc1);

	if (FAILED(hr)) {
		rt_log("[d3d12] no swap chain: %08lx\n", (unsigned long)hr);
		return 0;
	}
	IDXGIFactory4_MakeWindowAssociation(fac, g_hwnd, DXGI_MWA_NO_ALT_ENTER);
	hr = IDXGISwapChain1_QueryInterface(sc1, &IID_IDXGISwapChain3,
					    (void **)&g_swap);
	IDXGISwapChain1_Release(sc1);
	if (FAILED(hr))
		return 0;
	/* at most two frames queued for the display, as on D3D11 */
	if (SUCCEEDED(IDXGISwapChain3_QueryInterface(
		    g_swap, &IID_IDXGISwapChain2, (void **)&sc2))) {
		IDXGISwapChain2_SetMaximumFrameLatency(sc2, 2);
		g_wait_obj = IDXGISwapChain2_GetFrameLatencyWaitableObject(sc2);
		IDXGISwapChain2_Release(sc2);
	}
	swap_views();
	return 1;
}

int g9_init(void *sdl_window, int vsync)
{
	g_win = sdl_window;
	const char *vs = getenv("XIV_VSYNC");

	g_vsync = vs ? atoi(vs) != 0 : vsync;
	g_debug = getenv("XIV_D3D_DEBUG") && atoi(getenv("XIV_D3D_DEBUG"));
	g_prof = getenv("XIV_D3D_PROF") && atoi(getenv("XIV_D3D_PROF"));
	dx_pace_init(&g_pace, g_prof, g_vsync);
	g_dump_dir = getenv("XIV_D3D_DUMP");
	g_sync_compile = getenv("XIV_D3D_SYNC") &&
			 atoi(getenv("XIV_D3D_SYNC"));
	SDL_PropertiesID props = SDL_GetWindowProperties(g_win);

	g_hwnd = (HWND)SDL_GetPointerProperty(
		props, SDL_PROP_WINDOW_WIN32_HWND_POINTER, NULL);
	if (!g_hwnd) {
		rt_log("[d3d12] no window handle\n");
		return 0;
	}
	if (g_debug) {
		ID3D12Debug *dbg = NULL;

		if (SUCCEEDED(D3D12GetDebugInterface(&IID_ID3D12Debug,
						     (void **)&dbg))) {
			ID3D12Debug_EnableDebugLayer(dbg);
			ID3D12Debug_Release(dbg);
		} else {
			rt_log("[d3d12] no debug layer\n");
			g_debug = 0;
		}
	}
	IDXGIFactory4 *fac = NULL;
	HRESULT hr = CreateDXGIFactory2(0, &IID_IDXGIFactory4, (void **)&fac);

	if (SUCCEEDED(hr))
		hr = D3D12CreateDevice(NULL, D3D_FEATURE_LEVEL_11_0,
				       &IID_ID3D12Device, (void **)&g_dev);
	if (FAILED(hr)) {
		rt_log("[d3d12] no device: %08lx\n", (unsigned long)hr);
		g_dev = NULL;
		return 0;
	}
	if (g_debug)
		ID3D12Device_QueryInterface(g_dev, &IID_ID3D12InfoQueue,
					    (void **)&g_info);
	D3D12_COMMAND_QUEUE_DESC qd = { D3D12_COMMAND_LIST_TYPE_DIRECT, 0,
					D3D12_COMMAND_QUEUE_FLAG_NONE, 0 };

	if (FAILED(ID3D12Device_CreateCommandQueue(g_dev, &qd,
						   &IID_ID3D12CommandQueue,
						   (void **)&g_queue)))
		return 0;
	for (int i = 0; i < NF; ++i)
		if (FAILED(ID3D12Device_CreateCommandAllocator(
			    g_dev, D3D12_COMMAND_LIST_TYPE_DIRECT,
			    &IID_ID3D12CommandAllocator,
			    (void **)&g_fr[i].alloc)))
			return 0;
	if (FAILED(ID3D12Device_CreateCommandList(
		    g_dev, 0, D3D12_COMMAND_LIST_TYPE_DIRECT, g_fr[0].alloc,
		    NULL, &IID_ID3D12GraphicsCommandList, (void **)&g_list)) ||
	    FAILED(ID3D12Device_CreateFence(g_dev, 0, D3D12_FENCE_FLAG_NONE,
					    &IID_ID3D12Fence,
					    (void **)&g_fence)))
		return 0;
	ID3D12GraphicsCommandList_Close(g_list);
	g_fence_ev = CreateEventA(NULL, FALSE, FALSE, NULL);
	if (!heaps_init() || !root_init())
		return 0;
	UINT rt = D3D12_FORMAT_SUPPORT1_TEXTURE2D |
		  D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE |
		  D3D12_FORMAT_SUPPORT1_RENDER_TARGET;

	dx_has_565 = has_format(DXGI_FORMAT_B5G6R5_UNORM, rt);
	dx_has_5551 = has_format(DXGI_FORMAT_B5G5R5A1_UNORM, rt);
	dx_has_4444 = has_format(DXGI_FORMAT_B4G4R4A4_UNORM, rt);
	dx_has_bgrx_rt = has_format(DXGI_FORMAT_B8G8R8X8_UNORM, rt);
	if (!swap_init(fac))
		return 0;
	if (g_prof)
		timing_init();
	begin_list(1);
	if (!util_init())
		return 0;
	cache_dir_init();
	lib_init();

	D3D12_FEATURE_DATA_FEATURE_LEVELS fl;
	D3D_FEATURE_LEVEL want[] = { D3D_FEATURE_LEVEL_12_1,
				     D3D_FEATURE_LEVEL_12_0,
				     D3D_FEATURE_LEVEL_11_1,
				     D3D_FEATURE_LEVEL_11_0 };
	IDXGIAdapter1 *ad = NULL;
	DXGI_ADAPTER_DESC1 adesc;
	char name[128] = "?";

	memset(&fl, 0, sizeof(fl));
	fl.NumFeatureLevels = 4;
	fl.pFeatureLevelsRequested = want;
	ID3D12Device_CheckFeatureSupport(g_dev, D3D12_FEATURE_FEATURE_LEVELS,
					 &fl, sizeof(fl));
	if (SUCCEEDED(IDXGIFactory4_EnumAdapterByLuid(
		    fac, ID3D12Device_GetAdapterLuid(g_dev), &IID_IDXGIAdapter1,
		    (void **)&ad))) {
		IDXGIAdapter1_GetDesc1(ad, &adesc);
		WideCharToMultiByte(CP_UTF8, 0, adesc.Description, -1, name,
				    sizeof(name), NULL, NULL);
		IDXGIAdapter1_Release(ad);
	}
	IDXGIFactory4_Release(fac);
	rt_log("[d3d12] %s, feature level %u.%u, %ux%u, vsync %d, tearing %d, 16-bit formats %d%d%d, shader cache %s\n",
	       name, (unsigned)fl.MaxSupportedFeatureLevel >> 12,
	       ((unsigned)fl.MaxSupportedFeatureLevel >> 8) & 15, g_swap_w,
	       g_swap_h, g_vsync, g_tearing, dx_has_565, dx_has_5551,
	       dx_has_4444, g_cache_dir[0] ? g_cache_dir : "off");
	return 1;
}
