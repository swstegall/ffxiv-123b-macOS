/*
 * The platform layer on Windows (x64). See plat.h.
 * - Paths are UTF-8 in the runtime and UTF-16 for the system.
 * - Waiting on an address is WaitOnAddress, the futex of Windows.
 * - Sleeps use a high-resolution waitable timer. Sleep() rounds up to the
 *   system tick (up to 15.6 ms), far too coarse for frame pacing.
 */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "plat.h"
#include "runtime.h"

#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002
#endif

const char plat_path_sep = '\\';

void *plat_reserve(size_t size)
{
	return VirtualAlloc(NULL, size, MEM_RESERVE, PAGE_NOACCESS);
}

void *plat_reserve_at(void *at, size_t size)
{
	void *p = VirtualAlloc(at, size, MEM_RESERVE, PAGE_NOACCESS);
	if (p && p != at) {
		VirtualFree(p, 0, MEM_RELEASE);
		return NULL;
	}
	return p;
}

int plat_commit(void *p, size_t size)
{
	return VirtualAlloc(p, size, MEM_COMMIT, PAGE_READWRITE) != NULL;
}

/* A later commit gives zeroed pages back, as Win32 promises the guest. */
void plat_decommit(void *p, size_t size)
{
	VirtualFree(p, size, MEM_DECOMMIT);
}

/* --- threads ------------------------------------------------------------ */
uint32_t plat_thread_id(void)
{
	return (uint32_t)GetCurrentThreadId();
}

typedef struct ThreadStart {
	void (*fn)(void *);
	void *arg;
} ThreadStart;

static DWORD WINAPI thread_entry(LPVOID p)
{
	ThreadStart s = *(ThreadStart *)p;

	free(p);
	s.fn(s.arg);
	return 0;
}

int plat_thread_start(void (*fn)(void *), void *arg)
{
	ThreadStart *s = malloc(sizeof(*s));

	if (!s)
		return 0;
	s->fn = fn;
	s->arg = arg;
	/* Translated frames are large: 8 MB committed as needed. */
	HANDLE h = CreateThread(NULL, 8u << 20, thread_entry, s,
				STACK_SIZE_PARAM_IS_A_RESERVATION, NULL);
	if (!h) {
		free(s);
		return 0;
	}
	CloseHandle(h);
	return 1;
}

static RT_TLS HANDLE t_timer;

static void sleep_ns(uint64_t ns)
{
	if (!t_timer) {
		t_timer = CreateWaitableTimerExW(
			NULL, NULL, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
			TIMER_ALL_ACCESS);
		if (!t_timer) {
			Sleep((DWORD)((ns + 999999) / 1000000));
			return;
		}
	}
	LARGE_INTEGER due;

	due.QuadPart = -(LONGLONG)(ns / 100); /* relative, 100 ns units */
	if (!due.QuadPart)
		due.QuadPart = -1;
	SetWaitableTimer(t_timer, &due, 0, NULL, NULL, FALSE);
	WaitForSingleObject(t_timer, INFINITE);
}

void plat_sleep_ns(uint64_t ns)
{
	sleep_ns(ns);
}

void plat_sleep_ms(uint32_t ms)
{
	if (ms == ~0u) {
		for (;;)
			Sleep(INFINITE);
	}
	if (!ms) {
		SwitchToThread();
		return;
	}
	sleep_ns((uint64_t)ms * 1000000u);
}

void plat_yield(void)
{
	SwitchToThread();
}

/* --- waiting on an address ---------------------------------------------- */
void plat_wait32(volatile uint32_t *addr, uint32_t expected)
{
	WaitOnAddress(addr, &expected, 4, INFINITE);
}

void plat_wait32_ms(volatile uint32_t *addr, uint32_t expected, uint32_t ms)
{
	WaitOnAddress(addr, &expected, 4, ms == ~0u ? INFINITE : ms);
}

void plat_wake_all32(volatile uint32_t *addr)
{
	WakeByAddressAll((void *)addr);
}

/* --- atomics and time --------------------------------------------------- */
uint32_t plat_atomic_add32(volatile uint32_t *p, uint32_t v)
{
	return __atomic_fetch_add(p, v, __ATOMIC_SEQ_CST);
}

uint32_t plat_atomic_cas32(volatile uint32_t *p, uint32_t expected,
			   uint32_t desired)
{
	__atomic_compare_exchange_n(p, &expected, desired, 0, __ATOMIC_SEQ_CST,
				    __ATOMIC_SEQ_CST);
	return expected;
}

uint64_t rt_monotonic_ns(void)
{
	static uint64_t freq;
	LARGE_INTEGER c;

	if (!freq) {
		LARGE_INTEGER f;

		QueryPerformanceFrequency(&f);
		freq = (uint64_t)f.QuadPart;
	}
	QueryPerformanceCounter(&c);
	uint64_t t = (uint64_t)c.QuadPart;

	return t / freq * 1000000000u + t % freq * 1000000000u / freq;
}

/* 100 ns units since 1601 to ms since 1970 */
static uint64_t ft_ms(FILETIME ft)
{
	uint64_t t = ((uint64_t)ft.dwHighDateTime << 32) | ft.dwLowDateTime;

	return t < 116444736000000000ull ?
		       0 :
		       (t - 116444736000000000ull) / 10000u;
}

uint64_t plat_wall_ms(void)
{
	FILETIME ft;

	GetSystemTimePreciseAsFileTime(&ft);
	return ft_ms(ft);
}

/* --- paths -------------------------------------------------------------- */
/* UTF-8 to a malloc'd UTF-16 string, or NULL */
static wchar_t *wide(const char *s)
{
	int n = MultiByteToWideChar(CP_UTF8, 0, s, -1, NULL, 0);

	if (n <= 0)
		return NULL;
	wchar_t *w = malloc((size_t)n * sizeof(wchar_t));

	if (w)
		MultiByteToWideChar(CP_UTF8, 0, s, -1, w, n);
	return w;
}

unsigned char *plat_read_file(const char *path, size_t *size)
{
	PlatFile *f = plat_file_open(path, PLAT_READ);

	if (!f)
		return NULL;
	int64_t n = plat_file_size(f);
	unsigned char *buf = n >= 0 ? malloc(n > 0 ? (size_t)n : 1) : NULL;

	if (buf && n > 0 && plat_file_read(f, buf, (uint32_t)n) != n) {
		free(buf);
		buf = NULL;
	}
	plat_file_close(f);
	if (buf)
		*size = (size_t)n;
	return buf;
}

void plat_debug(const char *text)
{
	fputs(text, stderr);
	if (IsDebuggerPresent())
		OutputDebugStringA(text);
}

/* --- files -------------------------------------------------------------- */
static RT_TLS PlatError t_error;

PlatError plat_error(void)
{
	return t_error;
}

static void set_error(void)
{
	switch (GetLastError()) {
	case ERROR_FILE_NOT_FOUND:
		t_error = PLAT_NOT_FOUND;
		break;
	case ERROR_PATH_NOT_FOUND:
	case ERROR_INVALID_NAME:
	case ERROR_BAD_PATHNAME:
	case ERROR_FILENAME_EXCED_RANGE:
	case ERROR_DIRECTORY:
		t_error = PLAT_PATH_NOT_FOUND;
		break;
	case ERROR_ACCESS_DENIED:
	case ERROR_SHARING_VIOLATION:
	case ERROR_WRITE_PROTECT:
		t_error = PLAT_ACCESS;
		break;
	case ERROR_FILE_EXISTS:
	case ERROR_ALREADY_EXISTS:
		t_error = PLAT_EXISTS;
		break;
	case ERROR_DIR_NOT_EMPTY:
		t_error = PLAT_NOT_EMPTY;
		break;
	default:
		t_error = PLAT_FAILED;
		break;
	}
}

static uint32_t g_fs_changes;

static void fs_changed(void)
{
	__atomic_add_fetch(&g_fs_changes, 1, __ATOMIC_RELEASE);
}

uint32_t plat_fs_changes(void)
{
	return __atomic_load_n(&g_fs_changes, __ATOMIC_ACQUIRE);
}

struct PlatFile {
	HANDLE h;
};

PlatFile *plat_file_open(const char *path, int flags)
{
	DWORD access = 0, disp;
	wchar_t *w = wide(path);

	if (!w) {
		t_error = PLAT_PATH_NOT_FOUND;
		return NULL;
	}
	if (flags & (PLAT_WRITE | PLAT_CREATE | PLAT_TRUNCATE | PLAT_EXCL))
		fs_changed();
	if (flags & PLAT_READ)
		access |= GENERIC_READ;
	if (flags & PLAT_WRITE)
		access |= GENERIC_WRITE;
	if (!access)
		access = GENERIC_READ;
	if (flags & PLAT_EXCL)
		disp = CREATE_NEW;
	else if ((flags & PLAT_CREATE) && (flags & PLAT_TRUNCATE))
		disp = CREATE_ALWAYS;
	else if (flags & PLAT_CREATE)
		disp = OPEN_ALWAYS;
	else if (flags & PLAT_TRUNCATE)
		disp = TRUNCATE_EXISTING;
	else
		disp = OPEN_EXISTING;
	/* Share everything as POSIX does. The game opens files twice. */
	HANDLE h = CreateFileW(w, access,
			       FILE_SHARE_READ | FILE_SHARE_WRITE |
				       FILE_SHARE_DELETE,
			       NULL, disp, FILE_ATTRIBUTE_NORMAL, NULL);
	free(w);
	if (h == INVALID_HANDLE_VALUE) {
		set_error();
		return NULL;
	}
	PlatFile *f = malloc(sizeof(*f));

	f->h = h;
	t_error = PLAT_OK;
	return f;
}

int64_t plat_file_read(PlatFile *f, void *buf, uint32_t n)
{
	DWORD got = 0;

	if (!ReadFile(f->h, buf, n, &got, NULL)) {
		set_error();
		return -1;
	}
	return got;
}

int64_t plat_file_write(PlatFile *f, const void *buf, uint32_t n)
{
	DWORD put = 0;

	if (!WriteFile(f->h, buf, n, &put, NULL)) {
		set_error();
		return -1;
	}
	return put;
}

int64_t plat_file_seek(PlatFile *f, int64_t offset, int whence)
{
	LARGE_INTEGER to, at;

	to.QuadPart = offset;
	if (!SetFilePointerEx(f->h, to, &at,
			      whence == 1 ? FILE_CURRENT :
			      whence == 2 ? FILE_END :
					    FILE_BEGIN)) {
		set_error();
		return -1;
	}
	return at.QuadPart;
}

int64_t plat_file_size(PlatFile *f)
{
	LARGE_INTEGER s;

	return GetFileSizeEx(f->h, &s) ? s.QuadPart : -1;
}

int plat_file_truncate(PlatFile *f)
{
	return SetEndOfFile(f->h) != 0;
}

int plat_file_flush(PlatFile *f)
{
	return FlushFileBuffers(f->h) != 0;
}

void plat_file_close(PlatFile *f)
{
	CloseHandle(f->h);
	free(f);
}

int plat_stat(const char *path, PlatStat *st)
{
	WIN32_FILE_ATTRIBUTE_DATA a;
	wchar_t *w = wide(path);
	BOOL ok = w && GetFileAttributesExW(w, GetFileExInfoStandard, &a);

	free(w);
	if (!ok) {
		set_error();
		return 0;
	}
	st->is_dir = !!(a.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY);
	st->readonly = !!(a.dwFileAttributes & FILE_ATTRIBUTE_READONLY);
	st->size = ((uint64_t)a.nFileSizeHigh << 32) | a.nFileSizeLow;
	st->ctime_ms = ft_ms(a.ftCreationTime);
	st->atime_ms = ft_ms(a.ftLastAccessTime);
	st->mtime_ms = ft_ms(a.ftLastWriteTime);
	return 1;
}

#define PATH_CALL(call)                \
	do {                           \
		wchar_t *w = wide(path); \
		BOOL ok = w && (call);   \
		free(w);                 \
		if (!ok)                 \
			set_error();     \
		return ok != 0;          \
	} while (0)

int plat_mkdir(const char *path)
{
	fs_changed();
	PATH_CALL(CreateDirectoryW(w, NULL));
}

int plat_rmdir(const char *path)
{
	fs_changed();
	PATH_CALL(RemoveDirectoryW(w));
}

int plat_unlink(const char *path)
{
	fs_changed();
	PATH_CALL(DeleteFileW(w));
}

int plat_rename(const char *from, const char *to)
{
	wchar_t *a = wide(from), *b = wide(to);

	fs_changed();
	BOOL ok = a && b && MoveFileExW(a, b, MOVEFILE_REPLACE_EXISTING);

	free(a);
	free(b);
	if (!ok)
		set_error();
	return ok != 0;
}

struct PlatDir {
	HANDLE h;
	WIN32_FIND_DATAW fd;
	int first;
	char name[MAX_PATH * 4];
};

PlatDir *plat_dir_open(const char *path)
{
	size_t n = strlen(path);
	char *pat = malloc(n + 3);

	memcpy(pat, path, n);
	strcpy(pat + n, n && (path[n - 1] == '\\' || path[n - 1] == '/') ?
				"*" :
				"\\*");
	wchar_t *w = wide(pat);

	free(pat);
	PlatDir *d = calloc(1, sizeof(*d));

	d->h = w ? FindFirstFileW(w, &d->fd) : INVALID_HANDLE_VALUE;
	free(w);
	if (d->h == INVALID_HANDLE_VALUE) {
		set_error();
		/* an empty directory still opens */
		if (GetLastError() != ERROR_FILE_NOT_FOUND) {
			free(d);
			return NULL;
		}
	}
	d->first = 1;
	return d;
}

const char *plat_dir_next(PlatDir *d)
{
	if (d->h == INVALID_HANDLE_VALUE)
		return NULL;
	for (;;) {
		if (!d->first && !FindNextFileW(d->h, &d->fd))
			return NULL;
		d->first = 0;
		if (!wcscmp(d->fd.cFileName, L".") ||
		    !wcscmp(d->fd.cFileName, L".."))
			continue;
		WideCharToMultiByte(CP_UTF8, 0, d->fd.cFileName, -1, d->name,
				    sizeof(d->name), NULL, NULL);
		return d->name;
	}
}

void plat_dir_close(PlatDir *d)
{
	if (d->h != INVALID_HANDLE_VALUE)
		FindClose(d->h);
	free(d);
}

void plat_setenv(const char *name, const char *value)
{
	_putenv_s(name, value);
}

unsigned plat_cpu_count(void)
{
	DWORD n = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);

	return n ? n : 1;
}

/* --- time and memory ---------------------------------------------------- */
void plat_split_time(uint64_t ms, int local, PlatTime *t)
{
	uint64_t ft64 = ms * 10000u + 116444736000000000ull;
	FILETIME ft = { (DWORD)ft64, (DWORD)(ft64 >> 32) };
	SYSTEMTIME s;

	if (local) {
		FILETIME lt;

		FileTimeToLocalFileTime(&ft, &lt);
		FileTimeToSystemTime(&lt, &s);
	} else {
		FileTimeToSystemTime(&ft, &s);
	}
	t->year = s.wYear;
	t->month = s.wMonth;
	t->day_of_week = s.wDayOfWeek;
	t->day = s.wDay;
	t->hour = s.wHour;
	t->minute = s.wMinute;
	t->second = s.wSecond;
	t->ms = (int)(ms % 1000);
}

int32_t plat_utc_bias_minutes(void)
{
	TIME_ZONE_INFORMATION tz;
	DWORD r = GetTimeZoneInformation(&tz);

	return (int32_t)(tz.Bias +
			 (r == TIME_ZONE_ID_DAYLIGHT ? tz.DaylightBias : 0));
}

void plat_memory(uint64_t *total, uint64_t *avail)
{
	MEMORYSTATUSEX m = { sizeof(m) };

	GlobalMemoryStatusEx(&m);
	*total = m.ullTotalPhys;
	*avail = m.ullAvailPhys;
}
