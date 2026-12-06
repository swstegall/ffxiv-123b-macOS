/*
 * Windows' part of the client (tools/build_windows.py,
 * docs/platforms/windows.md).
 *
 * The game starts in host/xivboot.c's main, as on the Mac. The launcher or
 * tools/xiv_login.py signs in and starts xivboot with the launch argument
 * in XIV_ARGS.
 */
#include <stdint.h>

/* The window keeps SDL's default icon. */
void app_icon_from_image(uint32_t base)
{
	(void)base;
}
