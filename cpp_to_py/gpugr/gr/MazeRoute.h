#pragma once
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <iostream>
#include <vector>

namespace gr {

extern const int MAX_LAYER_NUM, MAX_PIN_NUM;

inline constexpr int kFineMazeUnreachable = 10'000'000;
inline constexpr int kMazePinStride = 500'000;
inline constexpr int kMazeRouteCapacitySlot = kMazePinStride - 1;
inline constexpr int kMazeMaxPins = 10'000;
inline constexpr int kMazeMarkStride = 10 * kMazeMaxPins;
inline constexpr int kMazeMaxLayers = 32;

class GPUMazeRouter {
public:
    // Checked allocations; false means "decline GGR" (AUD-A33h-001).
    bool startGPU(int device_id, int layer, int x, int y);
    void endGPU();
    void query();
    // false on a CUDA error: the caller declines GGR instead of the host being killed.
    bool run(int DIRECTION, int iterleft);

    // false on a CUDA error: the caller declines GGR (AUD-A33h-001).
    bool getResults(double &t,
                    int64_t *costSum,
                    int *pins,
                    int *dist,
                    int *fgprev,
                    int *wireCost,
                    int *viaCost,
                    int *wires,
                    int *vias,
                    int *routes,
                    int N,
                    int SCALE,
                    int DIRECTION,
                    int routesOffset,
                    int netId);

    const static int MAX_TOT_PIN_NUM = 1000000, MAX_NUM_NET = 100;

    int MAX_TURN_NUM = 10;
    int LAYER, X, Y, NX, NY; // 0: x-1,x,x+1...  1: y-1,y,y+1...
    int *costMap, *viaMap, *markMap, *cudaRoutedPin;

    int *cost, *via, *costL, *costR, *cudaMap, *reset;
    int *cudaPrev;
    const int MAX_PIN_SIZE_PER_NET = kMazePinStride, MAX_PIN_NUM = kMazeMaxPins;

    int firstTime = 0; // varible to determine whether the first run of TF
};
extern int counter1, counter2, counter3, counter4;
extern double time1;

}  // namespace gr
