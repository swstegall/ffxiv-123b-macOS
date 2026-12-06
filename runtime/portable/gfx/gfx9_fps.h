/*
 * The FPS counter for back ends that draw it from a small texture (D3D11,
 * D3D12). It is on unless XIV_FPS=0. The text reads "60.0 FPS 16.7 MS" and
 * is redone every half second.
 *
 * It is drawn on the CPU into FPS_W x FPS_H pixels, one per font pixel.
 * The back end scales it up with point sampling and blends it over the top
 * left of the picture.
 */
#pragma once

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "runtime.h"

#define FPS_CHARS 24
#define FPS_W (FPS_CHARS * 4 + 1)
#define FPS_H 7

static inline int fps_enabled(void)
{
	static int on = -1;

	if (on < 0) {
		const char *e = getenv("XIV_FPS");

		on = !e || strcmp(e, "0");
	}
	return on;
}

/*
 * Counts a frame. When the text changes, draws it into pix (FPS_W x FPS_H,
 * 0xAARRGGBB) and returns 1. *w is the width in use, in pixels.
 */
static inline int fps_frame(uint32_t *pix, int *w)
{
	/* 3x5 glyphs: 0-9 . F P S M space, rows of 3 bits from the top */
	static const uint16_t glyphs[16] = { 0x7B6F, 0x2C97, 0x73E7, 0x73CF,
					     0x5BC9, 0x79CF, 0x79EF, 0x7249,
					     0x7BEF, 0x7BCF, 0x0002, 0x79A4,
					     0x7BE4, 0x79CF, 0x5F6D, 0x0000 };
	static uint64_t since;
	static uint32_t frames;
	static int n;
	uint64_t now = rt_monotonic_ns();
	char text[32];

	if (!since)
		since = now;
	frames++;
	if (now - since < 500000000ull && n) {
		*w = n * 4 + 1;
		return 0;
	}
	double sec = (now - since) / 1e9;

	if (sec > 0)
		snprintf(text, sizeof(text), "%.1f FPS %.1f MS", frames / sec,
			 1000.0 * sec / frames);
	else
		snprintf(text, sizeof(text), "FPS");
	since = now;
	frames = 0;
	for (int i = 0; i < FPS_W * FPS_H; ++i)
		pix[i] = 0x8C000000u; /* black at 55% */
	n = 0;
	for (const char *c = text; *c && n < FPS_CHARS; ++c, ++n) {
		int g = *c >= '0' && *c <= '9' ? *c - '0' :
			*c == '.'	       ? 10 :
			*c == 'F'	       ? 11 :
			*c == 'P'	       ? 12 :
			*c == 'S'	       ? 13 :
			*c == 'M'	       ? 14 :
					 15;

		for (int y = 0; y < 5; ++y)
			for (int x = 0; x < 3; ++x)
				if (glyphs[g] >> (14 - (y * 3 + x)) & 1)
					pix[(y + 1) * FPS_W + 1 + n * 4 + x] =
						0xFFFFF266u;
	}
	*w = n * 4 + 1;
	return 1;
}
