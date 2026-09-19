#pragma once
#include "common/common.h"
#include "gpugr/db/GrNet.h"

namespace gr {

// Returns the number of ints written into @p points, or -1 to DECLINE this net
// (degree 0, degree above the pattern-router limit, malformed FLUTE result, or
// not enough remaining scratch). @p pointsCapacity / @p gbpointsCapacity are
// the remaining entries in the caller's buffers, checked before the first write.
int prepare(double &count,
            gr::GrNet &grNet,
            int *points,
            long long pointsCapacity,
            int routesOffset,
            int *gbpoints,
            long long gbpointsCapacity,
            int &gbPinOffset,
            int X,
            int Y,
            int N,
            int LAYER,
            int DIRECTION);

void prepareSingeNet(gr::GrNet &grNet, int routesOffset, int X, int Y, int N, int LAYER, int DIRECTION);

void prepareGrNets(std::vector<gr::GrNet> &grNets,
                   std::vector<int> &netsToRoute,
                   std::vector<int> &batchSizes,
                   std::vector<std::vector<int>> &points_cpu_vec,
                   std::vector<std::tuple<int, int, int>> &batchId2vec_info,
                   int *routesOffsetCPU,
                   int X,
                   int Y,
                   int N,
                   int LAYER,
                   int DIRECTION);

void patternRoute(int *points,
                  int batchSize,
                  int64_t *wireCostSum,
                  int *viaCost,
                  int *map,
                  int *prev,
                  int *wires,
                  int *vias,
                  int *routes,
                  int *gbpoints,
                  int *gbpinRoutes,
                  int X,
                  int Y,
                  int N,
                  int LAYER,
                  int DIRECTION);
}  // namespace gr