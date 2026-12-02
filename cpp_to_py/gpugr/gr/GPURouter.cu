#include "GPURouter.h"
#include "InCellUsage.cuh"
#include <cstdio>
#include <limits>
#include <memory>

namespace gr {

bool ggrQueryGpuMem(size_t* freeBytes, size_t* totalBytes) {
    return cudaMemGetInfo(freeBytes, totalBytes) == cudaSuccess;
}

constexpr int MAX_ROUTE_LEN_PER_PIN = 130;   // too large may exceed the maximum GPU memory

constexpr int INF = 10000000;
constexpr int MAX_COST = 10000000;

#define BLOCK_SIZE 512
#define BLOCK_NUMBER(n) (((n) + (BLOCK_SIZE) - 1) / BLOCK_SIZE)

__managed__ int STAMP = 0, wireLen, viaLen;

// Checked device allocation (rule #7): on ANY cudaMalloc/cudaMemset failure — fragmentation, a
// concurrent GPU user, an estimate error, or a query that could not admit the grid — log loudly and
// fail initialization ATOMICALLY, returning false. Leaving a null/partial buffer for a downstream
// kernel to dereference would crash or silently corrupt the route; declining here makes run_ggr skip
// writeGuides so the driver falls back loudly to its FLUTE interconnect estimate.
#define GGR_CK(call)                                                                              \
    do {                                                                                          \
        cudaError_t _e = (call);                                                                  \
        if (_e != cudaSuccess) {                                                                  \
            fprintf(stderr,                                                                        \
                    "GGR: GPU allocation failed (%s) at %s:%d — declining GGR; the caller keeps " \
                    "its interconnect estimate\n",                                                 \
                    cudaGetErrorString(_e), __FILE__, __LINE__);                                   \
            return false;                                                                         \
        }                                                                                         \
    } while (0)

// Capacity of the managed pattern-route scratch, in ints. These are the numbers
// prepare() is preflighted against; they were previously bare literals tested
// only AFTER the write (AUD-A33m-001).
static constexpr int kPointsCapacity = 20000000;
static constexpr int kGbPointsCapacity = 10000000;

bool GPURouter::initialize(int device_id, int layer, int x, int y, int N_, int cgxsize_, int cgysize_, int direction, int csrn_scale) {
    DEVICE_ID = device_id;
    DIRECTION = direction;
    COARSENING_SCALE = csrn_scale;
    cgxsize = cgxsize_;
    cgysize = cgysize_;

    LAYER = layer;
    N = N_;
    X = x;
    Y = y;
    // Null every grid buffer FIRST so a mid-sequence allocation failure leaves the rest null — the
    // destructor's unconditional cudaFree calls are then all safe (cudaFree(nullptr) is a no-op).
    dist = prev = wires = vias = modifiedWire = modifiedVia = isOverflowWire = isOverflowVia = allpins = nullptr;
    capacity = wireDist = fixedLength = fixed = cell_resource = unitShortCostDiscounted = nullptr;
    viaCost = cost = nullptr;
    costSum = nullptr;
    layerOvflTotal = layerOvflMax = nullptr;
    edgeOvflCounters = nullptr;
    if (!gpuMR.startGPU(device_id, layer, cgxsize_, cgysize_)) return false;
    // Macro-aware GGR: large hard macros force a big die -> large gcell grid, so the per-batch dist/prev
    // arrays sized (MAX_BATCH_SIZE+6)*gridGraphSize can exceed INT_MAX. gridGraphSize itself (LAYER*N*N,
    // ~36M at N<=2000) fits int32, but the batch-scaled products below overflow int32 BEFORE the sizeof
    // promotes to size_t. Make gridGraphSize int64 so every batch-scaled expression stays 64-bit.
    int64_t gridGraphSize = (int64_t)LAYER * N * N;
    GGR_CK(cudaMalloc(&dist, (MAX_BATCH_SIZE + 6) * gridGraphSize * sizeof(int)));
    GGR_CK(cudaMalloc(&prev, (MAX_BATCH_SIZE + 6) * gridGraphSize * sizeof(int)));
    GGR_CK(cudaMalloc(&capacity, gridGraphSize * sizeof(float)));
    GGR_CK(cudaMalloc(&wireDist, gridGraphSize * sizeof(float)));
    GGR_CK(cudaMalloc(&fixedLength, gridGraphSize * sizeof(float)));
    GGR_CK(cudaMalloc(&fixed, gridGraphSize * sizeof(float)));
    GGR_CK(cudaMalloc(&wires, gridGraphSize * sizeof(int)));
    GGR_CK(cudaMalloc(&vias, gridGraphSize * sizeof(int)));
    GGR_CK(cudaMemset(wires, 0, sizeof(int) * gridGraphSize));
    GGR_CK(cudaMemset(vias, 0, sizeof(int) * gridGraphSize));
    GGR_CK(cudaMalloc(&modifiedWire, gridGraphSize * sizeof(int)));
    GGR_CK(cudaMalloc(&modifiedVia, gridGraphSize * sizeof(int)));
    GGR_CK(cudaMalloc(&viaCost, gridGraphSize * sizeof(dtype)));
    GGR_CK(cudaMalloc(&cost, gridGraphSize * sizeof(dtype)));
    GGR_CK(cudaMalloc(&costSum, gridGraphSize * sizeof(int64_t)));
    GGR_CK(cudaMalloc(&cell_resource, gridGraphSize * sizeof(float)));
    GGR_CK(cudaMalloc(&isOverflowWire, gridGraphSize * sizeof(int)));
    GGR_CK(cudaMalloc(&isOverflowVia, gridGraphSize * sizeof(int)));
    GGR_CK(cudaMalloc(&unitShortCostDiscounted, LAYER * sizeof(float)));
    GGR_CK(cudaMallocManaged(&allpins, MAX_BATCH_SIZE * MAX_PIN_SIZE_PER_NET * sizeof(int)));
    // Edge-overflow accumulators (WiseSyn R2-19): 2*LAYER doubles + 2 counters, negligible next to
    // the per-batch dist/prev arrays but allocated through the same checked path.
    GGR_CK(cudaMallocManaged(&layerOvflTotal, 2 * LAYER * sizeof(double)));
    GGR_CK(cudaMallocManaged(&layerOvflMax, LAYER * sizeof(double)));
    GGR_CK(cudaMallocManaged(&edgeOvflCounters, 3 * sizeof(unsigned long long)));
    return true;
}

GPURouter::~GPURouter() {
    gpuMR.endGPU();
    cudaFree(dist);
    cudaFree(prev);
    cudaFree(capacity);
    cudaFree(wireDist);
    cudaFree(fixedLength);
    cudaFree(fixed);
    cudaFree(wires);
    cudaFree(vias);
    cudaFree(modifiedWire);
    cudaFree(modifiedVia);
    cudaFree(viaCost);
    cudaFree(cost);
    cudaFree(costSum);
    cudaFree(cell_resource);
    cudaFree(isOverflowWire);
    cudaFree(isOverflowVia);
    cudaFree(unitShortCostDiscounted);
    cudaFree(allpins);
    cudaFree(layerOvflTotal);
    cudaFree(layerOvflMax);
    cudaFree(edgeOvflCounters);

    if(pins != nullptr) cudaFree(pins);
    if(pinNum != nullptr) cudaFree(pinNum);
    if(pinNumOffset != nullptr) cudaFree(pinNumOffset);
    if(routes != nullptr) cudaFree(routes);
    if(routesOffset != nullptr) cudaFree(routesOffset);
    if(isOverflowNet != nullptr) cudaFree(isOverflowNet);
    if(points != nullptr) cudaFree(points);
    if(gbpoints != nullptr) cudaFree(gbpoints);
    if(gbpinRoutes != nullptr) cudaFree(gbpinRoutes);
    if(gbpin2netId != nullptr) cudaFree(gbpin2netId);
    if(plPinId2gbPinId != nullptr) cudaFree(plPinId2gbPinId);

    if(routesOffsetCPU != nullptr) { delete[] routesOffsetCPU; }
    if(pinNumCPU != nullptr) { delete[] pinNumCPU; }
}

void GPURouter::setUnitViaMultiplier(float value) {
    unitViaMultiplier = value;
}

void GPURouter::setUnitVioCost(std::vector<float>& values, float discount) {
    //printf("??? setUnitVioCost %.2f\n", discount);
    float temp[100];
    for(int i = 0; i < LAYER; i++)
        temp[i] = values[i] * discount;
    cudaMemcpy(unitShortCostDiscounted, temp, LAYER * sizeof(float), cudaMemcpyHostToDevice);
}

void GPURouter::setLogisticSlope(float value) {
    logisticSlope = value;
}

void GPURouter::setUnitViaCost(float value) {
    unitViaCost = value;
}

void GPURouter::setMap(const std::vector<float> &cap, const std::vector<float> &wir, const std::vector<float> &fixedL, const std::vector<float> &fix) {
    int gridGraphSize = LAYER * N * N;
    auto copy = [&] (const std::vector<float> &vec, float *target) {
        cudaMemcpy(target, vec.data(), gridGraphSize * sizeof(float), cudaMemcpyHostToDevice);
    };
    copy(cap, capacity);
    copy(wir, wireDist);
    copy(fixedL, fixedLength);
    copy(fix, fixed);
}

__global__ void calculateCellResource(float *cell_resource, int *wires, float *fixed, int *vias, const float *capacity, int N, int LAYER, int tot, RouteResourceModel model) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= tot) return;
    cell_resource[idx] = cellResource(idx, wires, fixed, vias, capacity, N, LAYER, model);
}

__global__ void calculateCoarseCost(float *cell_resource, int *cost, int *wires, float *fixed, int *vias, float *capacity, int N, int xsize, int ysize, int X, int Y, int LAYER, int DIRECTION, int COARSENING_SCALE) {
    int layer = blockIdx.x / xsize, x = blockIdx.x % xsize, y = threadIdx.x;
    if(layer == 0) {
        cost[blockIdx.x * blockDim.x + threadIdx.x] = 10000000;
        return;
    }
    int minx = x * COARSENING_SCALE, maxx = min(X - 1, x * COARSENING_SCALE + COARSENING_SCALE - 1);
    int miny = y * COARSENING_SCALE, maxy = min(Y - 1, y * COARSENING_SCALE + COARSENING_SCALE - 1);
    float ans = 0;
    if(DIRECTION ^ (layer & 1)) {
        if(y + 1 < ysize) {
            float sum = 0;
            for(int i = minx; i <= maxx; i++)
                for(int j = miny; j <= maxy; j++) {
                    //if(layer == 1 && x == 3 && y == 18)
                    //    printf("GPU %d %d: %.2lf\n", i, j, cellResource(layer * N * N + i * N + j, wires, fixed, vias, capacity, N, LAYER));
                    sum += cell_resource[layer * N * N + i * N + j];
                }
            ans += 1.0 * COARSENING_SCALE / max(0.1, sum / (maxx - minx + 1) / (maxy - miny + 1));
            //if(layer == 1 && x == 3 && y == 18)
            //    printf("sum: %.2lf\n", sum);
            sum = 0;
            for(int i = minx; i <= maxx; i++)
                for(int j = miny + COARSENING_SCALE; j <= min(Y - 1, maxy + COARSENING_SCALE); j++) {
                    //if(layer == 1 && x == 3 && y == 18)
                    //    printf("GPU %d %d: %.2lf\n", i, j, cellResource(layer * N * N + i * N + j, wires, fixed, vias, capacity, N, LAYER));
                    sum += cell_resource[layer * N * N + i * N + j];
                }
            ans += 1.0 * COARSENING_SCALE / max(0.1, sum / (maxx - minx + 1) / (min(Y - 1, maxy + COARSENING_SCALE) - miny - COARSENING_SCALE + 1));
            //if(layer == 1 && x == 3 && y == 18)
            //    printf("sum: %.2lf\n", sum);
            cost[layer * xsize * ysize + x * ysize + y] = 100 * ans;
        }
    } else {
        if(x + 1 < xsize) {
            float sum = 0;
            for(int i = minx; i <= maxx; i++)
                for(int j = miny; j <= maxy; j++)
                    sum += cell_resource[layer * N * N + j * N + i];
            ans += 1.0 * COARSENING_SCALE / max(0.1, sum / (maxx - minx + 1) / (maxy - miny + 1));
            sum = 0;
            for(int i = minx + COARSENING_SCALE; i <= min(X - 1, maxx + COARSENING_SCALE); i++)
                for(int j = miny; j <= maxy; j++)
                    sum += cell_resource[layer * N * N + j * N + i];
            ans += 1.0 * COARSENING_SCALE / max(0.1, sum / (min(X - 1, maxx + COARSENING_SCALE) - minx - COARSENING_SCALE + 1) / (maxy - miny + 1));
            cost[layer * xsize * ysize + x * ysize + y] = 100 * ans;

        }
    }
}

__global__ void calculateCoarseVia(float *cell_resource, int *coarseVia, int *wires, float *fixed, int *vias, float *capacity, int N, int LAYER, int xsize, int ysize, int X, int Y, int DIRECTION, int COARSENING_SCALE) {
    int layer = blockIdx.x / xsize, x = blockIdx.x % xsize, y = threadIdx.x;
    int minx = x * COARSENING_SCALE, maxx = min(X - 1, x * COARSENING_SCALE + COARSENING_SCALE - 1);
    int miny = y * COARSENING_SCALE, maxy = min(Y - 1, y * COARSENING_SCALE + COARSENING_SCALE - 1);
    if(layer + 1 < LAYER) {
        float sum = 0, ans = 0;
        for(int i = minx; i <= maxx; i++)
            for(int j = miny; j <= maxy; j++)
                if((layer & 1) ^ DIRECTION)
                    sum += cell_resource[layer * N * N + i * N + j];
                else
                    sum += cell_resource[layer * N * N + j * N + i];

        ans += 1.0 / max((float)0.1, sum / (maxx - minx + 1) / (maxy - miny + 1));    
        sum = 0;
        for(int i = minx; i <= maxx; i++)
            for(int j = miny; j <= maxy; j++)
                if(!(layer & 1) ^ DIRECTION)
                    sum += cell_resource[(layer + 1) * N * N + i * N + j];
                else
                    sum += cell_resource[(layer + 1) * N * N + j * N + i];
        ans += 1.0 / max((float)0.1, sum / (maxx - minx + 1) / (maxy - miny + 1));   
        coarseVia[layer * xsize * ysize + x * ysize + y] = 100 * ans;
    }
}

// `count` is the batch-scaled total thread span (batchSize*LAYER*N*N), which can exceed INT_MAX on
// macro-heavy designs, so it and the flat index must be 64-bit. `total` is the single-grid size
// (LAYER*N*N, fits int32) used to wrap prev back into one net's grid.
__global__ void initMap(dtype *dist, int *prev, int total, int64_t count) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < count) {
        dist[idx] = kFineMazeUnreachable;
        prev[idx] = idx % total;
        //for(int i = 0; i < N; i++)
        //    dist[idx + i * total] = INF, prev[idx + i * total] = idx;
    }
}

/*
__managed__ float minval, maxval = 0;
__managed__ unsigned long long allroutecost = 0;
#define debug -1
__global__ void traceBack(int *modifiedWire, int *modifiedVia, dtype *dist, int *prev, int *wires, int *vias, int *pins, int *routes, int *routesOffset, int *cudaPos, int netId, int N, int flag) {
    routes += routesOffset[netId];
    dtype minDist = INF;
    int p = -1, lef = -1, rig = -1, finished = 1;
    for(int i = 0, cur = 1; i < pins[0]; i++) {
        //if(netId == debug || debug == -2)
        //    printf("pin %d\n", i);
        for(int j = 1; j <= pins[cur]; j++) {
            int pos = pins[cur + j];
            //if(netId == debug || debug == -2)
            //    printf("access point %d=(%d,%d,%d) dist: %d\n", cudaPos[pos], cudaPos[pos] / N / N, cudaPos[pos] % (N * N) / N, cudaPos[pos] % N, dist[pos]);
            if(dist[pos] == INF) finished = 0;
            if(dist[pos] > 0 && dist[pos] < minDist) {
                minDist = dist[pos];
                p = pos;
                lef = cur + 1;
                rig = cur + pins[cur];
            }
        }
        cur += pins[cur] + 1;
    }
    if(flag && finished == 0)
        printf("REAL ERROR: DISCONNECTED NET%d\n", netId);
    if(p == -1) {
        //printf("WARNING: No pin is connected in this round. NET ID: %d\n", netId);
        return;
    }
    //if(netId == debug)
    //    printf("Start tracing result: %d %d %d\n", p / N / N, p % (N * N) / N, p % N);
    maxval = std::max(maxval, 1.0 * dist[p]);
    int expected = p;
    while(dist[expected] > 0)
        expected = prev[expected];
    while(dist[p] > 0) {
        //if(netId == debug || debug == -2)
        //    printf("%d %d (%d, %d, %d): %d; prev: %d %d (%d, %d, %d): %d\n", p, cudaPos[p], cudaPos[p] / N / N, cudaPos[p] % (N * N) / N, cudaPos[p] % N, dist[p], prev[p],  cudaPos[prev[p]], cudaPos[prev[p]] / N / N, cudaPos[prev[p]] % (N * N) / N, cudaPos[prev[p]] % N, dist[prev[p]]);
        int minp = cudaPos[p], maxp = cudaPos[prev[p]], pre = prev[p];
        if(minp > maxp) {
            int temp = minp;
            minp = maxp;
            maxp = temp;
        }
        int lmin = minp / N / N, lmax = maxp / N / N, x = minp % (N * N) / N, y = minp % N;
        if(lmin != lmax) {
            for(int i = lmin; i <= lmax; i++) {
                int idx = i * N * N + ((i - lmin) % 2 ? y * N + x : x * N + y);
                if(i < lmax) {
                    atomicAdd(vias + idx, 1);
                    routes[routes[0]++] = idx;
                    routes[routes[0]++] = -1;
                    modifiedVia[idx] = STAMP;
                }
                //if(idx != cudaPos[pre])
                //    dist[idx] = 0;
            }
        } else {
            routes[routes[0]++] = minp;
            routes[routes[0]++] = maxp - minp;
            for(int i = minp; i <= maxp; i++) {
                if(i < maxp) {
                    atomicAdd(wires + i, 1);
                    modifiedWire[i] = STAMP;
                }
                //if(i != cudaPos[pre])
                //    dist[i] = 0;
            }
        }
        //if(dist[pre] + sum != distp)
        //    printf("ERROR: INCONSISTENT COST; net %d sum %d\n", netId, sum);
        dist[p] = 0;
        p = pre;
    }
    if(expected != p)
        printf("netid %d: TRACEBACK ERROR\n", netId);
    //printf("Expected tracing result: %d %d %d\n", expected / N / N, expected % (N * N) / N, expected % N);
    //if(netId == debug)
    //    printf("Final tracing result: %d %d %d\n", p / N / N, p % (N * N) / N, p % N);
    for(int i = lef; i <= rig; i++) {
        dist[pins[i]] = 0;
        //if(debug == netId)
        //    printf("setting 0 distance: %d=%d,%d,%d\n", pins[i], pins[i] / N / N, pins[i] / N % N, pins[i] % N);
    }
    if(routes[0] > routesOffset[netId + 1] - routesOffset[netId])
        printf("%d **ERROR: ROUTE_LEN_PER_PIN INSUFFICENT; \n", routes[0]);
}
*/

__global__ void calculateWireCost(dtype *cost, float *wireDist, float *fixed, float *fixedLength, int *wires, int *vias, float *capacity, float *unitShortCost, float logisticSlope, int N, int LAYER, RouteResourceModel model) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(!(idx < LAYER * N * N && idx % N + 1 < N)) return;
    if(capacity[idx] < 0.01) {
        cost[idx] = INF;
        return;
    }
    int expectedLen = (fixed[idx] * fixedLength[idx] + wires[idx] * wireDist[idx]) / capacity[idx];
    float remain = capacity[idx] - (fixed[idx] + wires[idx] + 1 + twoCellsViaUsage(idx, vias, capacity, N, LAYER, model));
    //if(idx == 2 * N * N + 63)
    //    for(int i = 0; i < 9; i++)
    //    printf("%d unit %.2lf\n", i, unitShortCost[i]);
    float result = wireDist[idx] + expectedLen / (1.0 + exp(logisticSlope * remain)) * unitShortCost[idx / N / N];
    int result_r = static_cast<int>(result);
    cost[idx] = (result_r > MAX_COST ? MAX_COST : result_r);
}

__global__ void calculateViaCost(int *wires, float *fixed, float *capacity, dtype *viaCost, float unitViaMultiplier, float unitViaCost, float logisticSlope, int N, int LAYER) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    //if(idx >= viaLen) return;
    //idx = ids[idx];
    //if(modified[idx] != STAMP) return;
    if(idx >= (LAYER - 1) * N * N) return;
    int layer = idx / N / N + 1, y = idx % (N * N) / N, x = idx % N;
    float result = unitViaCost * (unitViaMultiplier + inCellViaCost(idx, wires, fixed, capacity, logisticSlope, N) + inCellViaCost(layer * N * N + x * N + y, wires, fixed, capacity, logisticSlope, N));
    //result /= 100;
    int result_r = static_cast<int>(result);
    viaCost[idx] = (result_r > MAX_COST ? MAX_COST : result_r);
}

__global__ void setStartCells(dtype *dist, int *pins, int N, int T) {
    pins += blockIdx.x * N + 2;
    // T is the single-grid size (LAYER*N*N); blockIdx.x*T is the per-batch offset into dist, which
    // exceeds INT_MAX / uint32 range on large grids — compute it in 64-bit.
    dist += (int64_t)blockIdx.x * T;
    for(int i = 1; i <= pins[0]; i++) {
        dist[pins[i]] = 0;
    }
}

__global__ void markUnrouteUsage(int *pins, int *vias, int cnt) {
    int cur = blockIdx.x * blockDim.x + threadIdx.x;
    if(cur < cnt) atomicAdd(vias + pins[cur], 1);
}

// How much gcell edge `idx` is over capacity, in tracks (0 when it fits). Single source of truth:
// the boolean per-net marking and the magnitude reduction below must never disagree about what
// "over capacity" means.
__device__ __forceinline__ float wireEdgeOverflow(
    int idx, const float *capacity, int *wires, int *vias, float *fixed, int N, int LAYER, const RouteResourceModel &model) {
    return edgeOverflow(wires[idx] + fixed[idx],
                        twoCellsViaUsage(idx, vias, capacity, N, LAYER, model),
                        capacity[idx]);
}

__global__ void markOverflowWires(const float *capacity, int *wires, int *vias, float *fixed, int *isOverflow, int N, int LAYER, RouteResourceModel model) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < LAYER * N * N && idx % N + 1 < N)
        isOverflow[idx] = (wireEdgeOverflow(idx, capacity, wires, vias, fixed, N, LAYER, model) > 0.0f);
}

// Per-layer reduction of the SAME per-edge overflow the marking uses. Edges with no capacity are
// not routable resources and are excluded from both the total and the denominator, so a padded grid
// cannot manufacture overflow.
__global__ void reduceEdgeOverflow(const float *capacity, int *wires, int *vias, float *fixed,
                                   double *layerTotal, double *layerMax,
                                   unsigned long long *counters, int N, int LAYER, RouteResourceModel model) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(!(idx < LAYER * N * N && idx % N + 1 < N)) return;
    if(!(capacity[idx] > 0.0f)) return;
    const int layer = idx / N / N;
    atomicAdd(counters + 1, 1ULL);
    // Wire-only, reported alongside so the verdict can be compared like-for-like with an external
    // router's wire-demand congestion table.
    const float wireOnly = edgeOverflow(wires[idx] + fixed[idx], 0.0f, capacity[idx]);
    if(wireOnly > 0.0f) {
        atomicAdd(counters + 2, 1ULL);
        atomicAdd(layerTotal + LAYER + layer, (double)wireOnly);
    }
    const float ovfl = wireEdgeOverflow(idx, capacity, wires, vias, fixed, N, LAYER, model);
    if(!(ovfl > 0.0f)) return;
    atomicAdd(counters, 1ULL);
    atomicAdd(layerTotal + layer, (double)ovfl);
    // Non-negative doubles order identically to their unsigned-long-long bit patterns, so a plain
    // integer atomicMax is an exact max here (CUDA has no double atomicMax).
    atomicMax((unsigned long long *)(layerMax + layer), (unsigned long long)__double_as_longlong((double)ovfl));
}

__global__ void markOverflowVias(const float *capacity, int *wires, int *vias, float *fixed, int *isOverflow, int N, int LAYER) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= (LAYER - 1) * N * N) return;
    int layer = idx / N / N + 1, y = idx % (N * N) / N, x = idx % N;
    int upper_idx = layer * N * N + x * N + y;
    isOverflow[idx] = (inCellUsedArea(idx, wires, fixed, N) > capacity[idx] || inCellUsedArea(upper_idx, wires, fixed, N) > capacity[upper_idx]);
}

__global__ void markOverflowNets(int *isOverflowVia, int *isOverflowWire, int *isOverflowNet, int *routes, int *routesOffset, int NET_NUM) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= NET_NUM) return;
    routes += routesOffset[idx];
    isOverflowNet[idx] = 0;
    if(routes[0] == -1) {
        // Routing failed outright for this net. Marked 2 rather than 1 so the host can separate
        // "unrouted" from "routed across a congested gcell": a solution that leaves nets unrouted
        // must never be preferred over one that resolves them, however low its congestion reads.
        // Everything downstream tests this value for nonzero, so the rip-up path is unchanged.
        isOverflowNet[idx] = 2;
        return;
    }
    //if(routes[0] == 0) return;
    for(int i = 1; i < routes[0]; i += 2) if(routes[i + 1] == -1) {
        if(isOverflowVia[routes[i]]) {
            isOverflowNet[idx] = 1;
            return;
        }
    } else {
        for(int j = 0; j < routes[i + 1]; j++)
            if(isOverflowWire[routes[i] + j]) {
                isOverflowNet[idx] = 1;
                return;
            }
    }
}

// Rebuild the wire/via demand grids from a route array. Segment encoding matches setToNets exactly:
// length > 0 is a wire run, -1 is a via, anything else is not a segment.
__device__ void adjustRouteDemand(const int *route, int count, int *wires, int *vias, int delta) {
    for (int i = 1; i < count; i += 2) {
        if (route[i + 1] > 0) {
            for (int j = 0; j < route[i + 1]; ++j)
                atomicAdd(wires + route[i] + j, delta);
        } else if (route[i + 1] == -1) {
            atomicAdd(vias + route[i], delta);
        }
    }
}

__global__ void commit(int *routes, int *routesOffset, int *wires, int *vias, int NET_NUM) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= NET_NUM) return;
    const int *route = routes + routesOffset[idx];
    adjustRouteDemand(route, route[0], wires, vias, 1);
}

__global__ void ripupOverflowNets(int *isOverflowNet, int *routes, int *routesOffset, int *wires, int *vias, int NET_NUM) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= NET_NUM || isOverflowNet[idx] == 0) return;
    routes += routesOffset[idx];
    adjustRouteDemand(routes, routes[0], wires, vias, -1);
    routes[0] = 1;
}

__global__ void restoreFailedMazeRoutes(const int *packedPins, int batchSize, int *routes,
                                        const int *previousRoutes, int *wires, int *vias,
                                        int *failedCount) {
    const int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= batchSize) return;
    const int offset = packedPins[slot * kMazePinStride];
    int *route = routes + offset;
    if (route[0] >= -1) return;
    adjustRouteDemand(route, -route[0] - 1, wires, vias, -1);
    const int *previous = previousRoutes + offset;
    adjustRouteDemand(previous, previous[0], wires, vias, 1);
    route[0] = previous[0];
    for (int i = 1; i < previous[0]; ++i) route[i] = previous[i];
    atomicAdd(failedCount, 1);
}

__global__ void getWires(int N, int LAYER, int *wires, int *ids) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int layer = idx / (N * N), x = idx / N % N, y = idx % N;
    // bool needsUpdate = false;
    for(int dl = -1; dl <= 1; dl++) if(0 <= layer + dl && layer + dl < LAYER)
        for(int dx = -1; dx <= 1; dx++) if(0 <= x + dx && x + dx < N)
            for(int dy = -1; dy <= 1; dy++) if(0 <= y + dy && y + dy < N)
                if(wires[(layer + dl) * N * N + (x + dx) * N + (y + dy)] == STAMP) {
                    ids[atomicAdd(&wireLen, 1)] = idx;
                    return;
                }
}

__global__ void getVias(int N, int LAYER, int *vias, int *ids) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int layer = idx / (N * N), x = idx / N % N, y = idx % N;
    // bool needsUpdate = false;
    for(int dl = -1; dl <= 1; dl++) if(0 <= layer + dl && layer + dl < LAYER)
        for(int dx = -1; dx <= 1; dx++) if(0 <= x + dx && x + dx < N)
            for(int dy = -1; dy <= 1; dy++) if(0 <= y + dy && y + dy < N)
                if(vias[(layer + dl) * N * N + (x + dx) * N + (y + dy)] == STAMP) {
                    ids[atomicAdd(&viaLen, 1)] = idx;
                    return;
                }
}

__global__ void calculateCostSum(int LAYER, int N, int *cost, int64_t *costSum) {
    extern __shared__ int64_t sum[];
    int a = threadIdx.x << 1, b = threadIdx.x << 1 | 1;
    for(int i = 1; i < LAYER; i++) {
        sum[a] = cost[i * N * N + blockIdx.x * N + N - 1 - a];
        sum[b] = cost[i * N * N + blockIdx.x * N + N - 1 - b];
        __syncthreads();
        for(int d = 0; (1 << d) < N; d++) {
            if(a >> d & 1)
                sum[a] += sum[(a >> d << d) - 1];
            if(b >> d & 1)
                sum[b] += sum[(b >> d << d) - 1];
            __syncthreads();
        }
        costSum[i * N * N + blockIdx.x * N + N - 1 - a] = sum[a];
        costSum[i * N * N + blockIdx.x * N + N - 1 - b] = sum[b];
        __syncthreads();
    }
}

__global__ void printWires(int *wires, int LAYER, int N) {
    for(int i = 0; i < LAYER; i++)
        for(int j = 0; j < N; j++)
            for(int k = 0; k < N; k++)
                if(wires[i * N * N + j * N + k]) printf("%d %d  ", i * N * N + j * N + k, wires[i * N * N + j * N + k]);
}

__global__ void output(int *wires, int *vias, int LAYER, int X, int Y, int N, int DIRECTION) {
    for(int i = 2; i < 3; i++)
        for(int j = 0; j < X; j++)
            for(int k = 0; k < Y; k++)
                if((i & 1) ^ DIRECTION) {
                    if(k + 1 < Y) printf("%d %d %d: %d\n", i, j, k, wires[i * N * N + j * N + k]);
                } else {
                    if(j + 1 < X) printf("%d %d %d: %d\n", i, j, k, wires[i * N * N + j * N + k]);
                }
        /*if((i & 1) ^ DIRECTION)
            for(int j = 0; j < X; j++)
                for(int k = 0; k < Y - 1; k++)
                    printf("%d %d %d: %d\n", i, j, k, wires[i * N * N + j * N + k]);
        else
            for(int j = 0; j < Y; j++)
                for(int k = 0; k < X - 1; k++)
                    printf("%d %d %d: %d\n", i, j, k, wires[i * N * N + j * N + k]);*/
}
/*
__global__ void generateBatch(int n, int *minx, int *maxx, int *miny, int *maxy, int *res, int *siz, int *used, int *flag) {
    //printf("thid %d %d\n", threadIdx.x, n);
    extern __shared__ int selected[];
    for(int i = threadIdx.x; i < n; i += blockDim.x) used[i] = 0;
    if(threadIdx.x == 0) selected[1] = 0;
    __syncthreads();
    while(selected[1] < n) {
        int cur = selected[1];
        if(threadIdx.x == 0) selected[0] = n;
        __syncthreads();
        for(int i = threadIdx.x; i < n; i += blockDim.x) {
            if(used[i] == 0) atomicMin(selected, i);
            flag[i] = 0;
        }
        __syncthreads();
        #define allowed_overlap 2
        while(selected[0] < n) {
            int t = selected[0];
            __syncthreads();
            if(threadIdx.x == 0) res[cur++] = t, used[t] = 1, selected[0] = n;//, printf("%d ", t);
            __syncthreads();
            for(int offset = 0; offset < n; offset += blockDim.x) {
                int i = threadIdx.x + offset;
                if(i < n) {
                    if(used[i] == 0 && flag[i] == 0) {
                        if(maxx[i] + allowed_overlap < minx[t] || 
                        maxx[t] + allowed_overlap < minx[i] ||
                        maxy[i] + allowed_overlap < miny[t] ||
                        maxy[t] + allowed_overlap < miny[i]) atomicMin(selected, i);
                        else
                            flag[i] = 1;
                    }
                }
                __syncthreads();
                if(selected[0] < n) break;
            }
        }
        //if(threadIdx.x == 0) printf("\n");
        if(threadIdx.x == 0)
            siz[++siz[0]] = cur - selected[1], selected[1] = cur;
        __syncthreads();
    }
}
*/
__global__ void generateBatch(int n, int *minx, int *maxx, int *miny, int *maxy, int *res, int *siz, int *used) {
    extern __shared__ int shared[];
    if(threadIdx.x == 0) shared[0] = 0;
    __syncthreads();
    while(shared[0] < n) {
        if(threadIdx.x == 0) shared[2] = 0;
        __syncthreads();
        for(int i = 0; i < n; i++) if(used[i] == 0) {
            if(threadIdx.x == 0) shared[1] = 0;
            __syncthreads();
            #define allowed_overlap 2
            if(threadIdx.x < shared[2]) {
                if (maxx[i] + allowed_overlap < minx[res[threadIdx.x + shared[0]]] || 
                    maxx[res[threadIdx.x + shared[0]]] + allowed_overlap < minx[i] ||
                    maxy[i] + allowed_overlap < miny[res[threadIdx.x + shared[0]]] ||
                    maxy[res[threadIdx.x + shared[0]]] + allowed_overlap < miny[i]) {}
                else
                    shared[1] = 1;
            }
            __syncthreads();
            if(threadIdx.x == 0 && shared[1] == 0)
                res[shared[0] + shared[2]++] = i, used[i] = 1;
            __syncthreads();
        }
        if(threadIdx.x == 0) {
            siz[++siz[0]] = shared[2], shared[0] += shared[2];
            if(shared[2] > blockDim.x) printf("ERROR in kernel\n");
        }
        __syncthreads();
    }
}

bool GPURouter::route(std::vector<GrNet> &nets, int iter) {
    logger.info("GPU Routing start... DIRECTION: %d", DIRECTION);

    double prtime = 0, prpreparetime = 0, batchgentime = 0, timer2 = 0;

    std::vector<int> netsToRoute;
    std::unique_ptr<int, decltype(&cudaFree)> previousRoutes(nullptr, cudaFree);
    int *failedCount = nullptr;
    if(iter > 0) {
        logger.info("Maze Routing...");
        const std::size_t routeCount = routesOffsetCPU[NET_NUM];
        int *snapshot = nullptr;
        GGR_CK(cudaMallocManaged(&snapshot, (routeCount + 1) * sizeof(int)));
        previousRoutes.reset(snapshot);
        GGR_CK(cudaMemcpy(snapshot, routes, routeCount * sizeof(int), cudaMemcpyDefault));
        failedCount = snapshot + routeCount;
        GGR_CK(cudaMemset(failedCount, 0, sizeof(int)));
        ripupOverflowNets<<<BLOCK_NUMBER(NET_NUM), BLOCK_SIZE>>> (isOverflowNet, routes, routesOffset, wires, vias, NET_NUM);
        GGR_CK(cudaDeviceSynchronize());
        for(size_t netId = 0; netId < nets.size(); netId++) 
            if(isOverflowNet[netId] && !nets[netId].noroute) {
                netsToRoute.emplace_back(netId);
                // if(nets[netId].noroute) printf("ERROR: net %d is noroute but overflow\n", netId);
            }
    } else {
        logger.info("Pattern Routing...");
        // int cnt = 0;
        for(int i = 0; i < nets.size(); i++) 
            if(!nets[i].noroute) netsToRoute.emplace_back(i);
            /*else {
                auto &temp = nets[i].getPins();
                for(auto e : temp)
                    for(auto f : e)
                        allpins[cnt++] = f;
                if(cnt > MAX_BATCH_SIZE * MAX_PIN_SIZE_PER_NET) std::cerr << "ERROR!\n";
            }
        markUnrouteUsage<<<BLOCK_NUMBER(cnt), BLOCK_SIZE>>> (allpins, vias, cnt);
        cudaDeviceSynchronize();*/
    }
    std::vector<int> batchSizes;
    {
        double t = clock();
        constexpr bool check_vis_correctness = false;
        std::vector<int> s = netsToRoute;
        int margin = 0; // NOTE: margin == 0 is okay for PR, but do not check for MR
        //int margin = iter ? 0 : 2;
        std::sort(s.begin(), s.end(), [&] (int l, int r) {
            int area_l = nets[l].area();
            int area_r = nets[r].area();
            if (area_l == area_r) {
                return l > r;
            }
            return area_l > area_r;
            //return nets[l].area() * 1.0 / nets[l].getPins().size() > nets[r].area() * 1.0 / nets[r].getPins().size();
        });
        // std::sort(s.begin(), s.end(), [&] (int l, int r) {
        //     int hpwl_l = nets[l].hpwl();
        //     int hpwl_r = nets[r].hpwl();
        //     if (hpwl_l == hpwl_r) return l > r;
        //     return hpwl_l < hpwl_r;
        // });
        //for(int i = 0; i < s.size(); i++)
        //    printf("%d, [%d, %d] [%d, %d]\n", s[i], nets[s[i]].lowerx, nets[s[i]].upperx, nets[s[i]].lowery, nets[s[i]].uppery);
        /*int n = netsToRoute.size();
        nt *minx, *maxx, *miny, *maxy, *res, *siz, *used, *flag;
        cudaMallocManaged(&minx, n * sizeof(int));
        cudaMallocManaged(&maxx, n * sizeof(int));
        cudaMallocManaged(&miny, n * sizeof(int));
        cudaMallocManaged(&maxy, n * sizeof(int));
        cudaMallocManaged(&res, n * sizeof(int));
        cudaMallocManaged(&siz, (n + 1) * sizeof(int));
        cudaMalloc(&used, n * sizeof(int));
        cudaMalloc(&flag, n * sizeof(int));

        siz[0] = 0;
        for(int i = 0; i < n; i++) {
            auto &net = nets[s[i]];
            minx[i] = net.lowerx;
            maxx[i] = net.upperx;
            miny[i] = net.lowery;
            maxy[i] = net.uppery;
        }

        generateBatch<<<1, 1024, 3 * sizeof(int)>>> (n, minx, maxx, miny, maxy, res, siz, used);
        cudaDeviceSynchronize();

        for(int i = 0; i < n; i++)
            netsToRoute[i] = s[res[i]];
        for(int i = 1; i <= siz[0]; i++)
            batchSizes.emplace_back(siz[i]);*/
        /*int startpos = 0;
        for(auto e : batchSizes) {
            for(int i = startpos; i < startpos + e; i++)
                for(int j= startpos; j < i; j++) {
                    int n1 = netsToRoute[i], n2 = netsToRoute[j];
                    if(maxx[n1] + 2 < minx[n2] ||
                       maxx[n2] + 2 < minx[n1] ||
                       maxy[n1] + 2 < miny[n2] ||
                       maxy[n2] + 2 < miny[n2]) {}
                    else
                        printf("ERROR: overlap %d %d!\n", i, j);
                }
                
            startpos += e;
        }*/
        //static std::vector<std::vector<int>> vis(2000, std::vector<int> (2000, 0));
        /*RangedBitset<1600> test;
        test.set(10, 128, 1);
        printf("%d\n", test.check_all(9, 128, 1));
        printf("%d\n", test.check_all(13, 128, 1));
        printf("%d\n", test.check_all(9, 128, 0));
        printf("%d\n", test.check_all(13, 128, 0));
        exit(0);*/
        // const int LEN = 10;
        if (std::max(X, Y) >= 2000) {
            logger.warning("Extremely large gridgraph may cause error during batch generation.");
        }
        if (vis.size() == 0) {
            vis.resize(2000, std::vector<short>(2000, 0));
            visLL.resize(2000, std::vector<short>(2000, 0));
            visRR.resize(2000, std::vector<short>(2000, 0));
        }
        auto noConflict = [&] (int netId) {
            const auto &net = nets[netId];
            //int blockL = net.lowery / LEN, blockR = net.uppery / LEN;
            //if(blockL == blockR) {
                // for(int i = net.lowerx; i <= net.upperx; i++) 
                //     for(int j = net.lowery; j <= net.uppery; j++)
                //         if(vis[i][j]) return false;
                for(int i = std::max(0, net.lowerx - margin); i <= net.upperx + margin; i++) 
                    for(int j = std::max(0, net.lowery - margin); j <= net.uppery + margin; j++)
                        if(vis[i][j]) return false;
            /*} else {
                for(int i = net.lowerx; i <= net.upperx; i++) {
                    if(visLL[i][net.lowery] || visRR[i][net.uppery]) return false;
                    for(int j = blockL + 1; j < blockR; j++)
                        if(visLL[i][j * LEN]) return false;
                }
            }*/
            return true;
        };
        auto insert = [&] (int netId) {
            //double t = clock();
            const auto &net = nets[netId];           
            int xl = std::max(0, net.lowerx - margin), xr = net.upperx + margin;
            int yl = std::max(0, net.lowery - margin), yr = net.uppery + margin;
            //int blockL = yl / LEN - (yl % LEN == 0), blockR = yr / LEN + (yr % LEN == 0);
            for(int i = xl; i <= xr; i++) {
                for(int j = yl; j <= yr; j++) {
                    if (check_vis_correctness) {
                        vis[i][j] += 1;
                    } else {
                        vis[i][j] = 1;
                    }
                }
                /*for(int j = yl; j <= (blockR - 1) * LEN; j++)
                    visLL[i][j] = 1;
                for(int j = (blockL + 1) * LEN; j <= yr; j++)
                    visRR[i][j] = 1;*/
            }
            //modify_cnt += clock() - t;
        };        
        auto remove = [&] (int netId) {
            const auto &net = nets[netId];           
            int xl = std::max(0, net.lowerx - margin), xr = net.upperx + margin;
            int yl = std::max(0, net.lowery - margin), yr = net.uppery + margin;
            //int blockL = yl / LEN - (yl % LEN == 0), blockR = yr / LEN + (yr % LEN == 0);
            for(int i = xl; i <= xr; i++) {
                for(int j = yl; j <= yr; j++) {
                    if (check_vis_correctness) {
                        vis[i][j] -= 1;
                    } else {
                        vis[i][j] = 0;
                    }
                }
                /*for(int j = yl; j <= (blockR - 1) * LEN; j++)
                    visLL[i][j] = 0;
                for(int j = (blockL + 1) * LEN; j <= yr; j++)
                    visRR[i][j] = 0;*/
            }
        };
        auto checkVis = [&] () {
            for (int i = 0; i < 2000; i++) {
                for (int j = 0; j < 2000; j++) {
                    if (vis[i][j] > 1) {
                        std::cout << "ERROR in batch generation" << std::endl;
                        return;
                    }
                }
            }
        };
        netsToRoute.clear();
        int lastUnroute = 0;
        // FIXME: if batch generation allows bbox overlap, data race would happen in PR kernel
        while(netsToRoute.size() < s.size()) {
            int sz = netsToRoute.size();
            // int last = lastUnroute;
            int cnt = 0;
            for(size_t i = lastUnroute; i < s.size(); i++) if(s[i] != -1) {
                bool no_conflict = 1;
                no_conflict = noConflict(s[i]);
                // older version, allow bbox overlap but much faster
                // if(nets[s[i]].area() * 2 < netsToRoute.size() - sz)
                //     no_conflict = noConflict(s[i]);
                // else for(size_t j = sz; j < netsToRoute.size(); j++) {
                //     const auto &a = nets[s[i]];
                //     const auto &b = nets[netsToRoute[j]];
                //     if(!(a.upperx + margin < b.lowerx || b.upperx + margin < a.lowerx || 
                //          a.uppery + margin < b.lowery || b.uppery + margin < a.lowery)) {
                //         no_conflict = 0;
                //         break;
                //     }
                // }
                if(no_conflict)
                    netsToRoute.emplace_back(s[i]), insert(s[i]), s[i] = -1, cnt = 0;
                else
                    cnt++;
                //if(cnt >= 100) break;
                if(iter && netsToRoute.size() - sz == MAX_BATCH_SIZE) break;
                if(!iter && netsToRoute.size() - sz == 250) break;
            }
            while(lastUnroute < s.size() && s[lastUnroute] == -1) lastUnroute++;
            if (check_vis_correctness) checkVis();
            for(int i = sz; i < netsToRoute.size(); i++)
                remove(netsToRoute[i]);
            batchSizes.emplace_back(netsToRoute.size() - sz);
        }
        batchgentime += clock() - t;
        logger.info("INFO: Batch Generation Time %.4f", batchgentime / CLOCKS_PER_SEC);
    }
    reverse(batchSizes.begin(), batchSizes.end());
    reverse(netsToRoute.begin(), netsToRoute.end());
    logger.info("number of batches: %d;  number of nets: %d", batchSizes.size(), netsToRoute.size());
    int startpos = 0; 
    int sumofpins = 0;
    // int lowestpins = 0;
    // int batch_cnt = 0;
    double mrtime = 0, costtime = 0;
    for(auto batchSize : batchSizes) {
        calculateWireCost<<<BLOCK_NUMBER(LAYER * N * N), BLOCK_SIZE>>> (cost, wireDist, fixed, fixedLength, wires, vias, capacity, unitShortCostDiscounted, logisticSlope, N, LAYER, resourceModel);
        calculateViaCost<<<BLOCK_NUMBER((LAYER - 1) * N * N), BLOCK_SIZE>>> (wires, fixed, capacity, viaCost, unitViaMultiplier, unitViaCost, logisticSlope, N, LAYER);   
        calculateCostSum<<<N, N / 2, N * sizeof(int64_t)>>> (LAYER, N, cost, costSum);
        if(iter == 0) {
            int offset = batchSize;
            int gbPinOffset = batchSize;
            if(points == nullptr) {
                // P2g: the per-iteration scratch was the last unchecked allocation in the route
                // loop — a failure here previously crashed in prepare() instead of declining.
                GGR_CK(cudaMallocManaged(&points, (size_t)kPointsCapacity * sizeof(int)));
                GGR_CK(cudaMallocManaged(&gbpoints, (size_t)kGbPointsCapacity * sizeof(int)));
            }
            // double prepare_part_time = 0;
            double prepare_detailed_time = 0;
            double t = clock();

            //if(startpos == 11394)
                //logger.info("net id %d", netsToRoute[startpos]);
            //netsToRoute[startpos] = 8026;
            for(int i = 0; i < batchSize; i++) {
                int netId = netsToRoute[startpos + i];
                points[i] = offset;
                gbpoints[i] = gbPinOffset;
                // Hand prepare() the REMAINING capacity of both managed buffers. It
                // preflights this net against them and returns -1 rather than writing
                // past either one; the overflow test used to run only afterwards
                // (AUD-A33m-001), and the degree guards were log-only (AUD-A33l-001).
                int advance = prepare(prepare_detailed_time, nets[netId], points + offset,
                                      (long long)kPointsCapacity - offset, routesOffsetCPU[netId],
                                      gbpoints + gbPinOffset,
                                      (long long)kGbPointsCapacity - gbPinOffset, gbPinOffset,
                                      X, Y, N, LAYER, DIRECTION);
                if (advance < 0) {
                    logger.error(
                        "GGR: pattern-route preparation declined net %d; declining GGR so the "
                        "caller keeps its interconnect estimate",
                        netId);
                    return false;
                }
                offset += advance;
            }
            timer2 += prepare_detailed_time;
            prpreparetime += clock() - t;
            t = clock();
            //cudaMemcpy(cuda_points, points, offset * sizeof(int), cudaMemcpyHostToDevice);
            patternRoute(points, batchSize, costSum, viaCost, dist, prev, wires, vias, routes, gbpoints, gbpinRoutes, X, Y, N, LAYER, DIRECTION);
            
            prtime += clock() - t;
        } else {
            calculateCellResource<<<BLOCK_NUMBER(LAYER * N * N), BLOCK_SIZE>>> (cell_resource, wires, fixed, vias, capacity, N, LAYER, LAYER * N * N, resourceModel);
            calculateCoarseCost<<<LAYER * cgxsize, cgysize>>> (cell_resource, gpuMR.cost, wires, fixed, vias, capacity, N, cgxsize, cgysize, X, Y, LAYER, DIRECTION, COARSENING_SCALE);    
            calculateCoarseVia<<<(LAYER - 1) * cgxsize, cgysize>>> (cell_resource, gpuMR.via, wires, fixed, vias, capacity, N, LAYER, cgxsize, cgysize, X, Y, DIRECTION, COARSENING_SCALE);
            if (!gpuMR.run(DIRECTION, iter)) return false;
            int pin10 = 0;
            for(int i = 0; i < batchSize; i++) {
                int netId = netsToRoute[startpos + i], cur = 0, *pins = allpins + i * MAX_PIN_SIZE_PER_NET;
                const auto& vec = nets[netId].getPins();
                if (vec.size() > static_cast<std::size_t>(gpuMR.MAX_PIN_NUM)) {
                    logger.error("GGR maze route: net %d exceeds the pin budget", netId);
                    return false;
                }
                pins[cur++] = routesOffsetCPU[netId];
                pins[cur++] = vec.size();
                pins[kMazeRouteCapacitySlot] = routesOffsetCPU[netId + 1] - routesOffsetCPU[netId];
                sumofpins += vec.size();
                if(vec.size() <= 10) pin10++;
                for(const auto& a : vec) {
                    if (a.size() >= static_cast<std::size_t>(kMazeRouteCapacitySlot - cur)) {
                        logger.error("GGR maze route: net %d exceeds the access-point budget", netId);
                        return false;
                    }
                    pins[cur++] = a.size();
                    for(auto b : a) {
                        pins[cur++] = b;
                        //if(b / N / N >= 5)
                            //std::cerr << "upper lower pins exist. " << b / N / N << std::endl;
                    }
                }
            }
            //printf("%d / %d = %.2lf\n", pin10, batchSize, pin10 * 1.0 / batchSize);
            // Batch-scaled span batchSize*LAYER*N*N can exceed INT_MAX on macro-heavy designs; compute
            // the launch block-count and the kernel's thread-span argument in 64-bit (BLOCK_NUMBER's
            // division then yields an in-range grid dim). The single-grid `total` (N*N*LAYER) stays int.
            initMap<<<BLOCK_NUMBER((int64_t)batchSize * LAYER * N * N), BLOCK_SIZE>>> (dist, prev, N * N * LAYER, (int64_t)batchSize * N * N * LAYER);
            setStartCells<<<batchSize, 1>>> (dist, allpins, MAX_PIN_SIZE_PER_NET, N * N * LAYER);
            double t = clock();
            if (!gpuMR.getResults(costtime, costSum, allpins, dist, prev, cost, viaCost, wires, vias, routes, N, COARSENING_SCALE, DIRECTION, batchSize, netsToRoute[startpos])) return false;
            restoreFailedMazeRoutes<<<BLOCK_NUMBER(batchSize), BLOCK_SIZE>>>(
                allpins, batchSize, routes, previousRoutes.get(), wires, vias, failedCount);
            GGR_CK(cudaDeviceSynchronize());
            mrtime += (clock() - t) * 1.0 / CLOCKS_PER_SEC;
        }
        //std::cerr << "pins: " << sumofpins << ' ' << 1.0 * sumofpins / netsToRoute.size() << std::endl;
        startpos += batchSize;
    }
    if(!iter) {
        logger.info("INFO: PR Prepare Time %.4f", prpreparetime / CLOCKS_PER_SEC);
        logger.info("INFO: PR Kernel Time %.4f", prtime / CLOCKS_PER_SEC);
    } else {
        logger.info("INFO: MR Func time %.4f", mrtime);
        logger.info("INFO: MR Cost calc time %.4f", costtime / CLOCKS_PER_SEC);
        logger.info("GGR maze reroute kept the prior route for %d failed replacements", *failedCount);
    }
    //output<<<1, 1>>> (wires, vias, LAYER, X, Y, N, DIRECTION);
    
    //gpuMR.query();
    //if(iter == db::setting.rrrIterLimit - 1) {
    recomputeOverflow(nets);
    return true;
}

void GPURouter::recomputeOverflow(std::vector<GrNet> &nets) {
    {
        markOverflowWires<<<BLOCK_NUMBER(LAYER * N * N), BLOCK_SIZE>>> (capacity, wires, vias, fixed, isOverflowWire, N, LAYER, resourceModel);
        markOverflowVias<<<BLOCK_NUMBER((LAYER - 1) * N * N), BLOCK_SIZE>>> (capacity, wires, vias, fixed, isOverflowVia, N, LAYER);
        markOverflowNets<<<BLOCK_NUMBER(NET_NUM), BLOCK_SIZE>>> (isOverflowVia, isOverflowWire, isOverflowNet, routes, routesOffset, NET_NUM);
        // Edge-level magnitude, reduced per layer, from the same predicate the marking uses.
        cudaMemset(layerOvflTotal, 0, 2 * LAYER * sizeof(double));
        cudaMemset(layerOvflMax, 0, LAYER * sizeof(double));
        cudaMemset(edgeOvflCounters, 0, 3 * sizeof(unsigned long long));
        reduceEdgeOverflow<<<BLOCK_NUMBER(LAYER * N * N), BLOCK_SIZE>>> (
            capacity, wires, vias, fixed, layerOvflTotal, layerOvflMax, edgeOvflCounters, N, LAYER, resourceModel);
        cudaDeviceSynchronize();
        int cnt = 0, unrouted = 0;
        for(size_t netId = 0; netId < nets.size(); netId++)
            if(isOverflowNet[netId]) {
                cnt++;
                if(isOverflowNet[netId] == 2) unrouted++;
                if(nets[netId].noroute) printf("ERROR: net %zu is noroute but overflow\n", netId);
            }
        numOvflNets = cnt;
        overflow = OverflowReport{};
        overflow.ovfl_nets = cnt;
        overflow.unrouted_nets = unrouted;
        overflow.ovfl_edges = (long long)edgeOvflCounters[0];
        overflow.routable_edges = (long long)edgeOvflCounters[1];
        overflow.wire_ovfl_edges = (long long)edgeOvflCounters[2];
        overflow.layer_total.assign(layerOvflTotal, layerOvflTotal + LAYER);
        overflow.layer_max.assign(layerOvflMax, layerOvflMax + LAYER);
        for(int l = 0; l < LAYER; l++) {
            overflow.total_edge_ovfl += overflow.layer_total[l];
            overflow.wire_edge_ovfl += layerOvflTotal[LAYER + l];
            if(overflow.layer_max[l] > overflow.max_edge_ovfl) overflow.max_edge_ovfl = overflow.layer_max[l];
        }
        // Edge overflow is the routability verdict; the net count is the secondary diagnostic.
        logger.info("Edge overflow: %.2f tracks over %lld of %lld gcell edges (worst edge %.2f); "
                    "wire-only %.2f over %lld edges | ovfl nets: %d (unrouted %d)",
                    overflow.total_edge_ovfl, overflow.ovfl_edges, overflow.routable_edges,
                    overflow.max_edge_ovfl, overflow.wire_edge_ovfl, overflow.wire_ovfl_edges,
                    cnt, unrouted);
    }
}

bool GPURouter::restoreRoutes(const std::vector<int> &snapshot, std::vector<GrNet> &nets) {
    if(routes == nullptr || routesOffsetCPU == nullptr) return false;
    if(snapshot.size() != (size_t)routesOffsetCPU[NET_NUM]) return false;
    // Put the kept pass back on the device and rebuild the demand grids from it, so the congestion
    // maps, the overflow report and the emitted guide all describe the SAME solution. Reporting a
    // discarded pass's congestion for an emitted route would be exactly the kind of plausible-but-
    // wrong result this work exists to remove.
    if(cudaMemcpy(routes, snapshot.data(), sizeof(int) * snapshot.size(), cudaMemcpyHostToDevice) != cudaSuccess)
        return false;
    const int64_t gridGraphSize = (int64_t)LAYER * N * N;
    if(cudaMemset(wires, 0, sizeof(int) * gridGraphSize) != cudaSuccess) return false;
    if(cudaMemset(vias, 0, sizeof(int) * gridGraphSize) != cudaSuccess) return false;
    commit<<<BLOCK_NUMBER(NET_NUM), BLOCK_SIZE>>> (routes, routesOffset, wires, vias, NET_NUM);
    if(cudaDeviceSynchronize() != cudaSuccess) return false;
    recomputeOverflow(nets);
    return true;
}

bool GPURouter::snapshotRoutes(std::vector<int> &out) {
    if(routes == nullptr || routesOffsetCPU == nullptr) return false;
    out.resize(routesOffsetCPU[NET_NUM]);
    if(cudaMemcpy(out.data(), routes, sizeof(int) * routesOffsetCPU[NET_NUM], cudaMemcpyDeviceToHost)
       != cudaSuccess) {
        out.clear();
        return false;
    }
    return true;
}

bool GPURouter::setFromNets(std::vector<GrNet> &nets, int numPlPin_) {
    NET_NUM = nets.size();
    pinNumCPU = new int[NET_NUM];
    routesOffsetCPU = new int[NET_NUM + 1];
    routesOffsetCPU[0] = 0;
    for(int i = 0; i < NET_NUM; i++) {
        const auto count = nets[i].getPins().size();
        const auto remaining = std::numeric_limits<int>::max() - routesOffsetCPU[i];
        if (count > static_cast<std::size_t>(remaining / MAX_ROUTE_LEN_PER_PIN)) {
            logger.error("GGR route offsets exceed the supported integer range at net %d", i);
            return false;
        }
        pinNumCPU[i] = static_cast<int>(count);
        routesOffsetCPU[i + 1] = pinNumCPU[i] * MAX_ROUTE_LEN_PER_PIN + routesOffsetCPU[i];
    }
    GGR_CK(cudaMallocManaged(&isOverflowNet, NET_NUM * sizeof(int)));
    GGR_CK(cudaMalloc(&routes, routesOffsetCPU[NET_NUM] * sizeof(int)));
    GGR_CK(cudaMemset(routes, 0, routesOffsetCPU[NET_NUM] * sizeof(int)));
    logger.info("total routes: %d", routesOffsetCPU[NET_NUM]);
    GGR_CK(cudaMalloc(&routesOffset, (NET_NUM + 1) * sizeof(int)));
    GGR_CK(cudaMemcpy(routesOffset, routesOffsetCPU, sizeof(int) * (NET_NUM + 1), cudaMemcpyHostToDevice));

    for (int netId = nets.size() - 1; netId >= 0; netId--) {
        auto& lastGrNet = nets[netId];
        if (lastGrNet.pin2gbpinId.size() > 0) {
            numGbPin = lastGrNet.pin2gbpinId[lastGrNet.pin2gbpinId.size() - 1] + 1;
            break;
        }
    }
    // numRoutes, routeId, routeId, routeId, routeId, numVias
    GGR_CK(cudaMalloc(&gbpinRoutes, 6 * numGbPin * sizeof(int)));
    GGR_CK(cudaMemset(gbpinRoutes, 0, 6 * numGbPin * sizeof(int)));

    // number of pins in placement database
    numPlPin = numPlPin_;
    std::vector<int> gbpin2netIdCPU(numGbPin);
    std::vector<int> plPinId2gbPinIdCPU(numPlPin, -1);
    for (int netId = 0; netId < nets.size(); netId ++) {
        for (int pinId = 0; pinId < nets[netId].getPins().size(); pinId++) {
            int gbpinId = nets[netId].pin2gbpinId[pinId];
            gbpin2netIdCPU[gbpinId] = netId;
            std::vector<int>& gpdbPinIds = nets[netId].pin2gpdbPinIds[pinId];
            for (int gpdbPinId : gpdbPinIds) {
                plPinId2gbPinIdCPU[gpdbPinId] = gbpinId;
            }
        }
    }
    GGR_CK(cudaMalloc(&gbpin2netId, numGbPin * sizeof(int)));
    GGR_CK(cudaMemcpy(gbpin2netId, gbpin2netIdCPU.data(), numGbPin * sizeof(int), cudaMemcpyHostToDevice));
    GGR_CK(cudaMalloc(&plPinId2gbPinId, numPlPin * sizeof(int)));
    GGR_CK(cudaMemcpy(plPinId2gbPinId, plPinId2gbPinIdCPU.data(), numPlPin * sizeof(int), cudaMemcpyHostToDevice));

    GGR_CK(cudaDeviceSynchronize());
    return true;
}

bool GPURouter::setToNets(std::vector<GrNet> &nets, const std::vector<int> *routesOverride) {
    // P2g: vector (not new[]) so the checked-copy early return cannot leak; an unchecked D2H copy
    // here previously read back garbage routes on failure instead of declining.
    std::vector<int> routesCPUBuf;
    // R2-19: read back the BEST iteration's routes when the rip-up loop kept a snapshot, not
    // whatever the last pass happened to leave on the device. A snapshot of the wrong length would
    // mean reading past its end, so an ill-sized one is refused rather than trusted.
    if (routesOverride != nullptr &&
        routesOverride->size() == static_cast<size_t>(routesOffsetCPU[NET_NUM])) {
        routesCPUBuf = *routesOverride;
    } else {
        if (routesOverride != nullptr) {
            std::cerr << "ERROR: GGR route snapshot has the wrong size ("
                      << routesOverride->size() << " vs " << routesOffsetCPU[NET_NUM]
                      << "); declining the route rather than reading past it\n";
            return false;
        }
        routesCPUBuf.resize(routesOffsetCPU[NET_NUM]);
        GGR_CK(cudaMemcpy(routesCPUBuf.data(), routes, sizeof(int) * routesOffsetCPU[NET_NUM],
                          cudaMemcpyDeviceToHost));
    }
    int *routesCPU = routesCPUBuf.data();
    int mx = 0;
    int num_net_use_too_many_route = 0;
    int num_net_no_route = 0;
    for(size_t netId = 0; netId < nets.size(); netId++) {
        std::vector<int> wires, vias;
        const int span = routesOffsetCPU[netId + 1] - routesOffsetCPU[netId];
        int *routesSub = routesCPU + routesOffsetCPU[netId];
        // AUD-A33n-001: routesSub[0] is a COUNT the device wrote. It was trusted:
        // it divided by an unguarded pinNumCPU[netId], the per-net span test only
        // incremented a counter, and the loop then read routesSub[i+1] up to that
        // count -- an out-of-bounds read of the host buffer, which either installs
        // corrupt wires/vias into the guide or faults the embedded interpreter
        // BEFORE WiseSyn's loud FLUTE fallback can decline. Validate instead.
        if (span <= 0 || pinNumCPU[netId] <= 0) {
            std::cerr << "ERROR: GGR net " << netId << " has a degenerate route span (" << span
                      << ") or pin count (" << pinNumCPU[netId]
                      << "); declining the route rather than reading past it\n";
            return false;
        }
        const int count = routesSub[0];
        // 0 is the untouched value: `routes` is cudaMemset to zero and traceBack writes a count of
        // at least 1 for every net it routes, so a net the router deliberately LEFT unrouted (one
        // routing pin, or none after a pin with no access point was omitted) reports 0 and has
        // nothing to read. Rejecting the whole read-back for it declined a route that was fine
        // everywhere else; reading nothing is what the guard below exists to guarantee, so this is
        // the safe case, not the unsafe one. Counted and reported once at the end.
        if (count == 0) {
            ++num_net_no_route;
            continue;
        }
        // Otherwise the count includes itself, then (location, length) pairs, so it is odd
        // and cannot exceed the net's own span.
        if (count < 1 || count > span || (count % 2) == 0) {
            std::cerr << "ERROR: GGR net " << netId << " reports " << count
                      << " route entries against a span of " << span
                      << " (must be odd and within the span); declining the route rather than "
                         "reading past it. If the count exceeds the span, MAX_ROUTE_LEN_PER_PIN ("
                      << MAX_ROUTE_LEN_PER_PIN << ") is too small for "
                      << (pinNumCPU[netId] > 0 ? count / pinNumCPU[netId] : count) << ".\n";
            return false;
        }
        mx = std::max(mx, count / pinNumCPU[netId]);
        for(int i = 1; i < count; i += 2) {
            if (routesSub[i + 1] > 0) {
                wires.emplace_back(routesSub[i]);
                wires.emplace_back(routesSub[i + 1]);
            } else if (routesSub[i + 1] == -1) {
                vias.emplace_back(routesSub[i]);
            }
        }
        nets[netId].setWires(wires);
        nets[netId].setVias(vias);
        //nets[netId].useExtraVias();
    };
    logger.info("max routes[0] = %d", mx);
    if (num_net_no_route > 0)
        logger.info("%d net(s) came back with no route (nothing for the router to connect)",
                    num_net_no_route);
    (void)num_net_use_too_many_route;
    return true;
}

}  // namespace gr
