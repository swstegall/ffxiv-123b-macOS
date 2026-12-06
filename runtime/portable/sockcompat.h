/*
 * BSD sockets for the host's own small servers (the probe, the test
 * plugin), on POSIX and on Winsock. The game's sockets go through ws2.c.
 */
#pragma once

#if defined(_WIN32)
#include <winsock2.h>
#include <ws2tcpip.h>

typedef SSIZE_T ssize_t;
#define sock_close closesocket

/* Winsock needs starting once per process; later calls only count up. */
static inline void sock_startup(void)
{
	WSADATA d;

	WSAStartup(MAKEWORD(2, 2), &d);
}

static inline void sock_recv_timeout(int fd, int seconds)
{
	DWORD ms = (DWORD)seconds * 1000u;

	setsockopt((SOCKET)fd, SOL_SOCKET, SO_RCVTIMEO, (const char *)&ms,
		   sizeof(ms));
}
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#define sock_close close

static inline void sock_startup(void)
{
}

static inline void sock_recv_timeout(int fd, int seconds)
{
	struct timeval tv = { seconds, 0 };

	setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
}
#endif
