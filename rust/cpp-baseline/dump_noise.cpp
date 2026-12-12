// Standalone dumper for FastNoiseLite noise and domain warps.
//
// It includes the REAL upstream `thirdparty/fast_noise/FastNoiseLite.h` (the
// `ZN_FastNoiseLite` engine, extracted into the build dir by `build_noise.sh`)
// and prints what it gives for a fixed set of settings and points, in a stable
// text format. The output lands in `voxel-core/tests/golden/fastnoise_lite_cpp.txt`
// and the Rust test `fastnoise_parity.rs` checks that the engine the port
// samples with gives every one of them in the same bits.
//
// This is the cheapest real C++-vs-Rust parity signal for the noise: the header
// needs nothing but `<cmath>`. Values are printed with 9 significant digits,
// which is enough to come back as the same `float`. The C++ is compiled the
// way Godot and the module are on a desktop: no fast-math, no multiplication
// folded into an addition, so every operation rounds once, as Rust does.

#include <cstdio>
#include "thirdparty/fast_noise/FastNoiseLite.h"

using fast_noise_lite::FastNoiseLite;

// Points of every size a terrain meets: at the origin, near, within a block,
// far out, where a float has few digits left, and then some more from a small
// generator, at every scale. The points are printed with the values, so the
// Rust test reads them instead of making them the same way.
static float POINTS[32][3];
static const int POINT_COUNT = 32;

static void make_points() {
	const float fixed[][3] = {
		{ 0.0f, 0.0f, 0.0f },
		{ 1.5f, 2.5f, 3.5f },
		{ -70.0f, 12.0f, 0.5f },
		{ 100.0f, 3.0f, -40.0f },
		{ 0.25f, 0.5f, 0.75f },
		{ -512.5f, 300.0f, 7.0f },
		{ 12345.625f, -7.5f, 0.125f },
		{ -0.001f, 999.0f, -1234.5f }
	};
	for (int i = 0; i < 8; ++i) {
		for (int a = 0; a < 3; ++a) {
			POINTS[i][a] = fixed[i][a];
		}
	}
	// 24 more: a unit of one of four scales (a thousandth to a hundred
	// thousand), each coordinate on its own.
	unsigned int state = 0x1234abcdu;
	const float SCALES[4] = { 0.001f, 1.0f, 1000.0f, 100000.0f };
	for (int i = 8; i < POINT_COUNT; ++i) {
		for (int a = 0; a < 3; ++a) {
			state = state * 1664525u + 1013904223u;
			const double unit = (double)(state >> 8) / 16777216.0; // 0..1
			state = state * 1664525u + 1013904223u;
			const int scale = (int)((state >> 16) & 3u);
			POINTS[i][a] = (float)((unit * 2.0 - 1.0) * (double)SCALES[scale]);
		}
	}
}

static void print(const FastNoiseLite &noise) {
	for (int i = 0; i < POINT_COUNT; ++i) {
		const float x = POINTS[i][0];
		const float y = POINTS[i][1];
		const float z = POINTS[i][2];
		// In 2D the point is `(x, z)`, as a 2D noise of a terrain samples it.
		std::printf(" %.9g %.9g", noise.GetNoise(x, z), noise.GetNoise(x, y, z));
	}
	std::printf("\n");
}

static const char *const NOISE_TYPES[] = { "OpenSimplex2", "OpenSimplex2S", "Cellular", "Perlin", "ValueCubic", "Value" };
static const char *const FRACTAL_TYPES[] = { "None", "FBm", "Ridged", "PingPong" };
static const char *const DISTANCES[] = { "Euclidean", "EuclideanSq", "Manhattan", "Hybrid" };
static const char *const RETURNS[] = { "CellValue", "Distance", "Distance2", "Distance2Add", "Distance2Sub", "Distance2Mul", "Distance2Div" };
static const char *const WARP_TYPES[] = { "OpenSimplex2", "OpenSimplex2Reduced", "BasicGrid" };
static const char *const WARP_FRACTALS[] = { "None", "Progressive", "Independent" };
static const char *const ROTATIONS[] = { "None", "ImproveXYPlanes", "ImproveXZPlanes" };

int main() {
	make_points();
	std::printf("FASTNOISELITE_CPP 1\n");
	std::printf("POINTS %d\n", POINT_COUNT);
	for (int i = 0; i < POINT_COUNT; ++i) {
		std::printf(" %.9g %.9g %.9g\n", POINTS[i][0], POINTS[i][1], POINTS[i][2]);
	}

	// Every kind with every fractal, at the library's own fractal settings
	// (3 octaves, lacunarity 2, gain 0.5, nothing weighted), then with others.
	struct FractalSettings { int octaves; float lacunarity; float gain; float weighted; float ping_pong; };
	const FractalSettings FRACTALS[2] = { { 3, 2.0f, 0.5f, 0.0f, 2.0f }, { 5, 1.7f, 0.6f, 0.4f, 2.5f } };
	for (int type = 0; type < 6; ++type) {
		for (int fractal = 0; fractal < 4; ++fractal) {
			for (int f = 0; f < 2; ++f) {
				FastNoiseLite noise;
				noise.SetNoiseType(static_cast<FastNoiseLite::NoiseType>(type));
				noise.SetFractalType(static_cast<FastNoiseLite::FractalType>(fractal));
				noise.SetFractalOctaves(FRACTALS[f].octaves);
				noise.SetFractalLacunarity(FRACTALS[f].lacunarity);
				noise.SetFractalGain(FRACTALS[f].gain);
				noise.SetFractalWeightedStrength(FRACTALS[f].weighted);
				noise.SetFractalPingPongStrength(FRACTALS[f].ping_pong);
				noise.SetFrequency(0.06f);
				noise.SetSeed(42);
				std::printf("NOISE %s %s %d\n", NOISE_TYPES[type], FRACTAL_TYPES[fractal], f);
				print(noise);
			}
		}
	}

	// Every way of measuring a cell and everything a cell returns, at jitters
	// within and beyond the unit range. One octave: a fractal of them is the
	// composition checked above.
	const float JITTERS[5] = { 1.0f, 0.75f, 0.0f, 1.5f, -1.0f };
	for (int distance = 0; distance < 4; ++distance) {
		for (int ret = 0; ret < 7; ++ret) {
			for (int j = 0; j < 5; ++j) {
				FastNoiseLite noise;
				noise.SetNoiseType(FastNoiseLite::NoiseType_Cellular);
				noise.SetCellularDistanceFunction(static_cast<FastNoiseLite::CellularDistanceFunction>(distance));
				noise.SetCellularReturnType(static_cast<FastNoiseLite::CellularReturnType>(ret));
				noise.SetCellularJitter(JITTERS[j]);
				noise.SetFrequency(0.06f);
				noise.SetSeed(42);
				std::printf("CELLULAR %s %s %d\n", DISTANCES[distance], RETURNS[ret], j);
				print(noise);
			}
		}
	}

	// The rotations of the 3D coordinates, on the smooth kinds.
	for (int type = 0; type < 6; ++type) {
		if (type == 2) {
			continue;
		}
		for (int rotation = 0; rotation < 3; ++rotation) {
			FastNoiseLite noise;
			noise.SetNoiseType(static_cast<FastNoiseLite::NoiseType>(type));
			noise.SetRotationType3D(static_cast<FastNoiseLite::RotationType3D>(rotation));
			noise.SetFrequency(0.06f);
			noise.SetSeed(42);
			std::printf("ROTATION %s %s\n", NOISE_TYPES[type], ROTATIONS[rotation]);
			print(noise);
		}
	}

	// Every warp type with every warp fractal: where a position is moved to,
	// in 2D `(x, z)` and in 3D. One setting is the library's own and one is
	// what Godot's resource starts from (5 octaves, lacunarity 6).
	const int WARP_OCTAVES[2] = { 3, 5 };
	const float WARP_LACUNARITIES[2] = { 2.0f, 6.0f };
	for (int type = 0; type < 3; ++type) {
		for (int fractal = 0; fractal < 3; ++fractal) {
			for (int f = 0; f < 2; ++f) {
				FastNoiseLite warp;
				warp.SetDomainWarpType(static_cast<FastNoiseLite::DomainWarpType>(type));
				warp.SetFractalType(static_cast<FastNoiseLite::FractalType>(fractal == 0 ? 0 : fractal + 3));
				warp.SetFractalOctaves(WARP_OCTAVES[f]);
				warp.SetFractalLacunarity(WARP_LACUNARITIES[f]);
				warp.SetFractalGain(0.5f);
				warp.SetFrequency(0.06f);
				warp.SetDomainWarpAmp(25.0f);
				warp.SetSeed(42);
				std::printf("WARP %s %s %d\n", WARP_TYPES[type], WARP_FRACTALS[fractal], f);
				for (int i = 0; i < POINT_COUNT; ++i) {
					float x = POINTS[i][0];
					float y = POINTS[i][1];
					float z = POINTS[i][2];
					warp.DomainWarp(x, z);
					std::printf(" %.9g %.9g", x, z);
					x = POINTS[i][0];
					y = POINTS[i][1];
					z = POINTS[i][2];
					warp.DomainWarp(x, y, z);
					std::printf(" %.9g %.9g %.9g", x, y, z);
				}
				std::printf("\n");
			}
		}
	}
	return 0;
}
