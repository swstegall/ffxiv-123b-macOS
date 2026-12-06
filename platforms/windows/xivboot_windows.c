/*
 * Windows' part of the client (tools/build_windows.py,
 * docs/platforms/windows.md).
 *
 * The game starts in host/xivboot.c's main, as on the Mac. The launcher or
 * tools/xiv_login.py signs in and starts xivboot with the launch argument
 * in XIV_ARGS.
 */
#include <stdint.h>

#include <SDL3/SDL.h>

/*
 * The game's icon is linked into the program as icon 1 (xivboot.rc).
 * SDL gives it to its window class in SDL_Init, which runs before main
 * reaches app_icon_from_image, so the hints are set before main.
 */
__attribute__((constructor)) static void app_icon_hint(void)
{
	SDL_SetHint(SDL_HINT_WINDOWS_INTRESOURCE_ICON, "1");
	SDL_SetHint(SDL_HINT_WINDOWS_INTRESOURCE_ICON_SMALL, "1");
}

/* The icon is already the window class's (app_icon_hint). */
void app_icon_from_image(uint32_t base)
{
	(void)base;
}
