/*
 * Discord Rich Presence talks over a Unix socket (host/xiv_discord.c). On
 * Windows it is a named pipe, not written yet, so presence is off.
 */
#include <stdint.h>

int xiv_discord_on(void)
{
	return 0;
}

void xiv_discord_net(int out, uint16_t op, uint32_t src, const uint8_t *p,
		     uint32_t n)
{
	(void)out, (void)op, (void)src, (void)p, (void)n;
}

void xiv_discord_init(void)
{
}

void xiv_discord_frame(void)
{
}
