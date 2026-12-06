/*
 * XIV_SAMPLE=<file>: a sampling profiler for the recompiled game on
 * Windows. The format and the report are sampler_posix.c's idea, but the
 * records differ: tools/debug/xiv_sample_win.py reads them.
 *
 * A thread wakes about every millisecond, stops each other thread of the
 * process in turn and unwinds its stack with the image's unwind tables.
 * Each sample carries the cycles the thread ran since its last one, so
 * the report can tell running threads from waiting ones. Stopping a thread
 * costs it a few thousand cycles itself.
 *
 * <file>.mods lists the loaded modules (base, size, path) for names
 * outside the game.
 *
 * Nothing here allocates while a thread is stopped: that thread may hold
 * the heap lock.
 */
#include <windows.h>
#include <timeapi.h>
#include <psapi.h>
#include <tlhelp32.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "runtime.h"

#define DEPTH 24
#define MAX_THREADS 256

typedef struct {
	uint32_t tid, ms;
	uint32_t kcycles; /* thousands of cycles since its last sample */
	uint32_t n; /* return addresses in pc[1..] */
	uint64_t pc[DEPTH];
} SampleRec;

typedef struct {
	DWORD tid;
	HANDLE h;
	ULONG64 cycles;
} Th;

static Th g_th[MAX_THREADS];
static int g_nth;

static void refresh_threads(DWORD self)
{
	HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
	THREADENTRY32 te = { sizeof(te) };
	DWORD pid = GetCurrentProcessId();

	if (snap == INVALID_HANDLE_VALUE)
		return;
	for (BOOL ok = Thread32First(snap, &te); ok;
	     ok = Thread32Next(snap, &te)) {
		if (te.th32OwnerProcessID != pid || te.th32ThreadID == self)
			continue;
		int known = 0;

		for (int i = 0; i < g_nth && !known; ++i)
			known = g_th[i].tid == te.th32ThreadID;
		if (known || g_nth == MAX_THREADS)
			continue;
		HANDLE h = OpenThread(THREAD_SUSPEND_RESUME |
					      THREAD_GET_CONTEXT |
					      THREAD_QUERY_INFORMATION,
				      FALSE, te.th32ThreadID);
		if (h)
			g_th[g_nth++] = (Th){ te.th32ThreadID, h, 0 };
	}
	CloseHandle(snap);
}

static uint32_t unwind(CONTEXT *c, uint64_t *pc)
{
	uint32_t n = 0;

	pc[n++] = c->Rip;
	while (n < DEPTH) {
		DWORD64 base;
		PRUNTIME_FUNCTION f = RtlLookupFunctionEntry(c->Rip, &base,
							     NULL);
		void *data;
		DWORD64 frame;

		if (f) {
			RtlVirtualUnwind(UNW_FLAG_NHANDLER, base, c->Rip, f, c,
					 &data, &frame, NULL);
		} else if (n == 1) {
			/* a leaf: the return address is on top */
			c->Rip = *(DWORD64 *)c->Rsp;
			c->Rsp += 8;
		} else {
			break;
		}
		if (!c->Rip)
			break;
		pc[n++] = c->Rip;
	}
	return n;
}

static char g_mods_path[1100];

/* the loaded modules, rewritten when their number changes */
static void write_modules(void)
{
	static DWORD last;
	HMODULE mods[512];
	DWORD need = 0;

	if (!K32EnumProcessModules(GetCurrentProcess(), mods, sizeof(mods),
				   &need) || need == last)
		return;
	last = need;
	FILE *f = fopen(g_mods_path, "w");

	if (!f)
		return;
	for (DWORD i = 0; i < need / sizeof(mods[0]) && i < 512; ++i) {
		MODULEINFO mi;
		char name[MAX_PATH];

		if (!K32GetModuleInformation(GetCurrentProcess(), mods[i], &mi,
					     sizeof(mi)) ||
		    !GetModuleFileNameA(mods[i], name, sizeof(name)))
			continue;
		fprintf(f, "%llx %lx %s\n", (unsigned long long)mi.lpBaseOfDll,
			(unsigned long)mi.SizeOfImage, name);
	}
	fclose(f);
}

static DWORD WINAPI sampler(void *arg)
{
	FILE *f = arg;
	DWORD self = GetCurrentThreadId();
	ULONGLONG t0 = GetTickCount64(), last_scan = 0, last_flush = 0;
	static SampleRec rec[MAX_THREADS];

	SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);
	timeBeginPeriod(1);
	for (;;) {
		ULONGLONG now = GetTickCount64();
		int nrec = 0;

		if (now - last_scan >= 500) {
			refresh_threads(self);
			write_modules();
			last_scan = now;
		}
		for (int i = 0; i < g_nth; ++i) {
			Th *t = &g_th[i];
			ULONG64 cyc = 0;

			if (!QueryThreadCycleTime(t->h, &cyc))
				continue;
			SampleRec *r = &rec[nrec];

			r->tid = t->tid;
			r->ms = (uint32_t)(now - t0);
			uint64_t d = (cyc - t->cycles) / 1000;

			r->kcycles = t->cycles ? (uint32_t)(d > 0xffffffffu ?
							0xffffffffu : d) : 0;
			t->cycles = cyc;
			if (SuspendThread(t->h) == (DWORD)-1)
				continue;
			CONTEXT c;

			c.ContextFlags = CONTEXT_CONTROL | CONTEXT_INTEGER;
			if (GetThreadContext(t->h, &c))
				r->n = unwind(&c, r->pc);
			else
				r->n = 0;
			ResumeThread(t->h);
			if (r->n)
				nrec++;
		}
		fwrite(rec, sizeof(rec[0]), nrec, f);
		if (now - last_flush >= 250)
			fflush(f), last_flush = now;
		Sleep(1);
	}
	return 0;
}

void sampler_start(void)
{
	const char *path = getenv("XIV_SAMPLE");

	if (!path)
		return;
	FILE *f = fopen(path, "wb");

	if (!f)
		return;
	setvbuf(f, NULL, _IOFBF, 1 << 20);
	snprintf(g_mods_path, sizeof(g_mods_path), "%s.mods", path);
	/* the image base, for symbols: the report subtracts it */
	uint64_t hdr[2] = { 0x31574d4153564958ull,
			    (uint64_t)GetModuleHandleA(NULL) };

	fwrite(hdr, sizeof(hdr), 1, f);
	HANDLE h = CreateThread(NULL, 0, sampler, f, 0, NULL);

	if (h)
		CloseHandle(h);
	rt_log("[sample] profiling to %s\n", path);
}
