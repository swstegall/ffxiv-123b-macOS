/*
 * Frame pacing for the D3D11 and D3D12 back ends.
 *
 * With XIV_D3D_PROF=1 it logs two lines every 600 frames:
 *
 * - cpu: the time between Present calls.
 * - shown: how long each frame stayed on screen, from DXGI's frame
 *   statistics (the refresh it went up on). This is what the player sees.
 *
 * Each has mean, spread and percentiles, and how many frames held 1, 2, 3...
 * refreshes. Smooth motion is all frames on the same count. A mix of 1 and
 * 2 judders even when the average frame rate looks fine.
 *
 * With XIV_PACE=1 and vsync it also paces: every frame stays on screen the
 * same whole number of refreshes k (Present's sync interval), and the game's
 * frame limiter is told refresh/k (g9_pace_hook).
 *
 * - k goes up when over a tenth of a half second's frames miss their
 *   refresh, down to about 30 fps at the lowest.
 * - k is tried one lower after a run with no misses, backing off when that
 *   fails again.
 */
#pragma once

#include <dxgi.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "runtime.h"

#define PACE_N 600

extern void (*g9_pace_hook)(uint32_t fps);

typedef struct DxPace {
	/* the report */
	int log;
	double cpu[PACE_N], shown[PACE_N];
	uint32_t ncpu, nshown, merged;
	uint8_t refreshes[PACE_N];
	uint64_t last_cpu;
	UINT last_present, last_sync;
	LARGE_INTEGER last_qpc, qpf;
	int no_stats;

	/* pacing */
	int on;
	volatile uint32_t k; /* refreshes per frame */
	volatile uint64_t refresh_ns; /* 0 until measured */
	uint32_t frames, misses;
	uint64_t new_ns; /* a different rate, until a second window agrees */
	int64_t win_qpc; /* the last vblank seen when the window began */
	UINT win_sync;
	double window_at, probe_at, probe_wait, probed_from;
} DxPace;

static void dx_pace_init(DxPace *p, int log, int vsync)
{
	const char *e = getenv("XIV_PACE");

	p->log = log;
	p->on = vsync && e && strcmp(e, "0");
	p->k = 1;
	p->probe_wait = 4;
}

/* Present's sync interval. */
static UINT dx_pace_interval(const DxPace *p)
{
	return p->on && p->refresh_ns ? p->k : 1;
}

/* The display's refresh in ns while presents are paced, else 0. */
static uint64_t dx_pace_refresh_ns(const DxPace *p)
{
	return p->on ? p->refresh_ns : 0;
}

static int dx_pace_cmp(const void *a, const void *b)
{
	double x = *(const double *)a, y = *(const double *)b;

	return x < y ? -1 : x > y;
}

static void dx_pace_line(const char *what, double *v, uint32_t n,
			 const uint8_t *refreshes)
{
	char hist[160] = "";
	double sum = 0, sq = 0;

	if (!n)
		return;
	if (refreshes) {
		uint32_t bins[6] = { 0 };
		int at = snprintf(hist, sizeof(hist), " | refreshes:");

		for (uint32_t i = 0; i < n; ++i)
			bins[refreshes[i] > 5 ? 5 : refreshes[i]]++;
		for (int k = 0; k < 6; ++k)
			if (bins[k])
				at += snprintf(hist + at, sizeof(hist) - at,
					       " %s%d=%u", k == 5 ? ">=" : "",
					       k, bins[k]);
	}
	qsort(v, n, sizeof(*v), dx_pace_cmp);
	for (uint32_t i = 0; i < n; ++i)
		sum += v[i], sq += v[i] * v[i];
	double mean = sum / n, sd = sqrt(fmax(0, sq / n - mean * mean));

	rt_log("[pace] %s ms: mean %.2f sd %.2f p50 %.2f p95 %.2f p99 %.2f max %.2f%s\n",
	       what, mean, sd, v[n / 2], v[n * 95 / 100], v[n * 99 / 100],
	       v[n - 1], hist);
}

static void dx_pace_set(DxPace *p, uint32_t k, const char *why)
{
	double hz = 1e9 / (double)p->refresh_ns;
	uint32_t fps = (uint32_t)ceil(hz / k);

	p->k = k;
	rt_log("[pace] %.1f Hz / %u: %u fps (%s)\n", hz, k, fps, why);
	if (g9_pace_hook)
		g9_pace_hook(fps);
}

/* Every half second: the display's rate, and k from the misses. */
static void dx_pace_update(DxPace *p, double now)
{
	if (p->window_at && now - p->window_at < 0.5)
		return;
	uint32_t frames = p->frames, misses = p->misses, k = p->k;
	uint64_t was = p->refresh_ns, ns;

	p->frames = p->misses = 0;
	p->window_at = now;
	/* Two vblanks half a second apart give the refresh exactly. */
	UINT syncs = p->last_sync - p->win_sync;
	int64_t qpc = p->last_qpc.QuadPart - p->win_qpc;

	if (!p->win_sync) {
		p->win_sync = p->last_sync, p->win_qpc = p->last_qpc.QuadPart;
		return;
	}
	if (syncs < 10)
		return;
	p->win_sync = p->last_sync, p->win_qpc = p->last_qpc.QuadPart;
	ns = (uint64_t)((double)qpc * 1e9 / (double)p->qpf.QuadPart / syncs);
	/* DXGI's counts slip while the game stalls: a new rate must hold. */
	if (was && fabs((double)ns - (double)was) > was / 50.0) {
		int same = p->new_ns &&
			   fabs((double)ns - (double)p->new_ns) <= ns / 50.0;

		p->new_ns = same ? 0 : ns;
		if (!same)
			return;
		was = 0;
	}
	p->new_ns = 0;
	p->refresh_ns = ns;
	double hz = 1e9 / (double)ns;

	if (!was) {
		/* A new display: the game's 60 fps in whole refreshes. */
		k = (uint32_t)ceil(hz / 60.0 - 0.05);
		dx_pace_set(p, k ? k : 1, "display");
		p->probe_at = now + p->probe_wait;
	} else if (frames >= 4 && misses * 10 > frames &&
		   k < (uint32_t)fmax(1.0, floor(hz / 30.0 + 0.1))) {
		/*
		 * Never below about 30 fps. A frame time that varies misses at
		 * any k, and each step down makes the limiter wait longer.
		 */
		if (p->probed_from && now - p->probed_from < 1.5)
			p->probe_wait = fmin(p->probe_wait * 2, 64);
		p->probed_from = 0;
		dx_pace_set(p, k + 1, "missed refreshes");
		p->probe_at = now + p->probe_wait;
	} else if (misses) {
		p->probe_at = now + p->probe_wait;
	} else if (k > 1 && now >= p->probe_at && hz / (k - 1) <= 120.5) {
		p->probed_from = now;
		dx_pace_set(p, k - 1, "trying faster");
		p->probe_at = now + p->probe_wait;
	} else if (p->probed_from && now - p->probed_from >= 1.5) {
		p->probed_from = 0;
		p->probe_wait = fmax(4, p->probe_wait / 2);
	}
}

/* After each Present. */
static void dx_pace_frame(DxPace *p, IDXGISwapChain *sc)
{
	uint64_t now = rt_monotonic_ns();
	DXGI_FRAME_STATISTICS st;

	if (!p->log && !p->on)
		return;
	if (p->last_cpu && p->ncpu < PACE_N)
		p->cpu[p->ncpu++] = (now - p->last_cpu) / 1e6;
	p->last_cpu = now;
	if (!p->qpf.QuadPart)
		QueryPerformanceFrequency(&p->qpf);
	/* Some swap chains never give statistics: stop asking after 120. */
	if (!p->no_stats &&
	    SUCCEEDED(IDXGISwapChain_GetFrameStatistics(sc, &st)) &&
	    st.PresentCount != p->last_present) {
		UINT frames = st.PresentCount - p->last_present;
		UINT refreshes = st.SyncRefreshCount - p->last_sync;
		int64_t qpc = st.SyncQPCTime.QuadPart - p->last_qpc.QuadPart;

		if (p->last_present) {
			uint32_t each = refreshes / frames;

			/* Several presents since the last look: split them. */
			if (frames > 1)
				p->merged += frames - 1;
			if (p->nshown < PACE_N) {
				p->shown[p->nshown] =
					qpc * 1e3 / p->qpf.QuadPart / frames;
				p->refreshes[p->nshown++] =
					(uint8_t)(each > 255 ? 255 : each);
			}
			p->frames += frames;
			if (each > p->k)
				p->misses += frames;
		}
		p->last_present = st.PresentCount;
		p->last_sync = st.SyncRefreshCount;
		p->last_qpc = st.SyncQPCTime;
	} else if (!p->last_present && p->ncpu > 120) {
		if (!p->no_stats && p->on)
			rt_log("[pace] no frame statistics from DXGI: not pacing\n");
		p->no_stats = 1;
		p->on = 0;
	}
	if (p->on)
		dx_pace_update(p, now / 1e9);
	if (p->ncpu < PACE_N)
		return;
	if (p->log) {
		dx_pace_line("cpu  ", p->cpu, p->ncpu, NULL);
		if (p->nshown)
			dx_pace_line("shown", p->shown, p->nshown,
				     p->refreshes);
		else
			rt_log("[pace] shown: no frame statistics from DXGI\n");
		if (p->merged)
			rt_log("[pace] %u frames timed together with the next\n",
			       p->merged);
	}
	p->ncpu = p->nshown = p->merged = 0;
}
