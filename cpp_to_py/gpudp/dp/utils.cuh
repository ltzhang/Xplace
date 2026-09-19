#pragma once

#include <cuda.h>
#include <cuda_runtime.h>
#include <float.h>
#include <limits.h>

#include <stdexcept>
#include <string>

#include "cub/cub.cuh"

// A GPU runtime failure must NOT kill the host.  These macros run inside an
// embedded interpreter: a std::exit here destroys the whole session and
// bypasses every recovery layer (the Python `except BaseException`, the
// caller's ok=False result, and the host's naive-placement restore).  Throw
// instead; pybind11 converts the exception into a Python exception the driver
// already catches.  The status is captured ONCE -- the previous code passed
// `expression` to cudaGetErrorString, re-issuing the CUDA call while building
// the error string.
#define checkCuda(expression)                                                                     \
    {                                                                                             \
        cudaError_t status = (expression);                                                        \
        if (status != cudaSuccess) {                                                              \
            throw std::runtime_error(std::string("CUDA runtime error: ") +                        \
                                     cudaGetErrorString(status) + " (" #expression ") at " +      \
                                     __FILE__ + ":" + std::to_string(__LINE__));                  \
        }                                                                                         \
    }

#define checkCurand(expression)                                                                   \
    {                                                                                             \
        curandStatus_t status = (expression);                                                     \
        if (status != CURAND_STATUS_SUCCESS) {                                                    \
            throw std::runtime_error(std::string("cuRAND error ") + std::to_string((int)status) + \
                                     " (" #expression ") at " + __FILE__ + ":" +                  \
                                     std::to_string(__LINE__));                                   \
        }                                                                                         \
    }

// Destructor-safe variant: a throw during stack unwinding calls std::terminate,
// which is worse than the exit it replaces.  Report and continue.
#define checkCurandNoThrow(expression)                                                            \
    {                                                                                             \
        curandStatus_t status = (expression);                                                     \
        if (status != CURAND_STATUS_SUCCESS) {                                                    \
            printf("cuRAND error %d (" #expression ") at %s:%d (ignored during teardown)\n",      \
                   (int)status, __FILE__, __LINE__);                                              \
        }                                                                                         \
    }

#define allocateCuda(var, size, type)                                                             \
    {                                                                                             \
        cudaError_t status = cudaMalloc(&(var), (size) * sizeof(type));                           \
        if (status != cudaSuccess) {                                                              \
            (var) = nullptr;                                                                      \
            throw std::runtime_error(std::string("cudaMalloc failed for " #var ": ") +            \
                                     cudaGetErrorString(status) + " at " + __FILE__ + ":" +       \
                                     std::to_string(__LINE__));                                   \
        }                                                                                         \
    }

#define allocateCopyCuda(var, rhs, size)                                                          \
    {                                                                                             \
        allocateCuda(var, size, decltype(*rhs));                                                  \
        checkCuda(cudaMemcpy(var, rhs, sizeof(decltype(*rhs)) * (size), cudaMemcpyHostToDevice)); \
    }

#define allocateCopyCpu(var, rhs, size, T)                                                         \
    {                                                                                              \
        var = (T*)malloc(sizeof(T) * (size));                                                      \
        checkCuda(cudaMemcpy((void*)var, (void*)rhs, sizeof(T) * (size), cudaMemcpyDeviceToHost)); \
    }


// For cuda::numeric_limits
namespace cuda {  // namespace cuda

template <typename T>
struct numeric_limits_base {
    typedef T type;
};
template <typename T>
struct numeric_limits : public numeric_limits_base<T> {};

template <>
struct numeric_limits<char> : public numeric_limits_base<char> {
    /** The minimum finite value, or for floating types with
      denormalization, the minimum positive normalized value.  */
    __host__ __device__ static constexpr type min() noexcept { return CHAR_MIN; }

    /** The maximum finite value.  */
    __host__ __device__ static constexpr type max() noexcept { return CHAR_MAX; }

    /** A finite value x such that there is no other finite value y
     *  where y < x.  */
    __host__ __device__ static constexpr type lowest() noexcept { return CHAR_MIN; }

    /** A the machine epsilon.  */
    __host__ __device__ static constexpr type epsilon() noexcept { return 0; }
};

template <>
struct numeric_limits<unsigned char> : public numeric_limits_base<unsigned char> {
    /** The minimum finite value, or for floating types with
      denormalization, the minimum positive normalized value.  */
    __host__ __device__ static constexpr type min() noexcept { return 0; }

    /** The maximum finite value.  */
    __host__ __device__ static constexpr type max() noexcept { return UCHAR_MAX; }

    /** A finite value x such that there is no other finite value y
     *  where y < x.  */
    __host__ __device__ static constexpr type lowest() noexcept { return 0; }

    /** A the machine epsilon.  */
    __host__ __device__ static constexpr type epsilon() noexcept { return 0; }
};

template <>
struct numeric_limits<short> : public numeric_limits_base<short> {
    /** The minimum finite value, or for floating types with
      denormalization, the minimum positive normalized value.  */
    __host__ __device__ static constexpr type min() noexcept { return SHRT_MIN; }

    /** The maximum finite value.  */
    __host__ __device__ static constexpr type max() noexcept { return SHRT_MAX; }

    /** A finite value x such that there is no other finite value y
     *  where y < x.  */
    __host__ __device__ static constexpr type lowest() noexcept { return SHRT_MIN; }

    /** A the machine epsilon.  */
    __host__ __device__ static constexpr type epsilon() noexcept { return 0; }
};

template <>
struct numeric_limits<unsigned short> : public numeric_limits_base<unsigned short> {
    /** The minimum finite value, or for floating types with
      denormalization, the minimum positive normalized value.  */
    __host__ __device__ static constexpr type min() noexcept { return 0; }

    /** The maximum finite value.  */
    __host__ __device__ static constexpr type max() noexcept { return USHRT_MAX; }

    /** A finite value x such that there is no other finite value y
     *  where y < x.  */
    __host__ __device__ static constexpr type lowest() noexcept { return 0; }

    /** A the machine epsilon.  */
    __host__ __device__ static constexpr type epsilon() noexcept { return 0; }
};

template <>
struct numeric_limits<int> : public numeric_limits_base<int> {
    /** The minimum finite value, or for floating types with
      denormalization, the minimum positive normalized value.  */
    __host__ __device__ static constexpr type min() noexcept { return INT_MIN; }

    /** The maximum finite value.  */
    __host__ __device__ static constexpr type max() noexcept { return INT_MAX; }

    /** A finite value x such that there is no other finite value y
     *  where y < x.  */
    __host__ __device__ static constexpr type lowest() noexcept { return INT_MIN; }

    /** A the machine epsilon.  */
    __host__ __device__ static constexpr type epsilon() noexcept { return 0; }
};

template <>
struct numeric_limits<unsigned int> : public numeric_limits_base<unsigned int> {
    /** The minimum finite value, or for floating types with
      denormalization, the minimum positive normalized value.  */
    __host__ __device__ static constexpr type min() noexcept { return 0; }

    /** The maximum finite value.  */
    __host__ __device__ static constexpr type max() noexcept { return UINT_MAX; }

    /** A finite value x such that there is no other finite value y
     *  where y < x.  */
    __host__ __device__ static constexpr type lowest() noexcept { return 0; }

    /** A the machine epsilon.  */
    __host__ __device__ static constexpr type epsilon() noexcept { return 0; }
};

template <>
struct numeric_limits<long> : public numeric_limits_base<long> {
    /** The minimum finite value, or for floating types with
      denormalization, the minimum positive normalized value.  */
    __host__ __device__ static constexpr type min() noexcept { return LONG_MIN; }

    /** The maximum finite value.  */
    __host__ __device__ static constexpr type max() noexcept { return LONG_MAX; }

    /** A finite value x such that there is no other finite value y
     *  where y < x.  */
    __host__ __device__ static constexpr type lowest() noexcept { return LONG_MIN; }

    /** A the machine epsilon.  */
    __host__ __device__ static constexpr type epsilon() noexcept { return 0; }
};

template <>
struct numeric_limits<unsigned long> : public numeric_limits_base<unsigned long> {
    /** The minimum finite value, or for floating types with
      denormalization, the minimum positive normalized value.  */
    __host__ __device__ static constexpr type min() noexcept { return 0; }

    /** The maximum finite value.  */
    __host__ __device__ static constexpr type max() noexcept { return ULONG_MAX; }

    /** A finite value x such that there is no other finite value y
     *  where y < x.  */
    __host__ __device__ static constexpr type lowest() noexcept { return 0; }

    /** A the machine epsilon.  */
    __host__ __device__ static constexpr type epsilon() noexcept { return 0; }
};

template <>
struct numeric_limits<long long> : public numeric_limits_base<long long> {
    /** The minimum finite value, or for floating types with
      denormalization, the minimum positive normalized value.  */
    __host__ __device__ static constexpr type min() noexcept { return LLONG_MIN; }

    /** The maximum finite value.  */
    __host__ __device__ static constexpr type max() noexcept { return LLONG_MAX; }

    /** A finite value x such that there is no other finite value y
     *  where y < x.  */
    __host__ __device__ static constexpr type lowest() noexcept { return LLONG_MIN; }

    /** A the machine epsilon.  */
    __host__ __device__ static constexpr type epsilon() noexcept { return 0; }
};

template <>
struct numeric_limits<unsigned long long> : public numeric_limits_base<unsigned long long> {
    /** The minimum finite value, or for floating types with
      denormalization, the minimum positive normalized value.  */
    __host__ __device__ static constexpr type min() noexcept { return 0; }

    /** The maximum finite value.  */
    __host__ __device__ static constexpr type max() noexcept { return ULLONG_MAX; }

    /** A finite value x such that there is no other finite value y
     *  where y < x.  */
    __host__ __device__ static constexpr type lowest() noexcept { return 0; }

    /** A the machine epsilon.  */
    __host__ __device__ static constexpr type epsilon() noexcept { return 0; }
};

template <>
struct numeric_limits<float> : public numeric_limits_base<float> {
    /** The minimum finite value, or for floating types with
      denormalization, the minimum positive normalized value.  */
    __host__ __device__ static constexpr type min() noexcept { return FLT_MIN; }

    /** The maximum finite value.  */
    __host__ __device__ static constexpr type max() noexcept { return FLT_MAX; }

    /** A finite value x such that there is no other finite value y
     *  where y < x.  */
    __host__ __device__ static constexpr type lowest() noexcept { return -FLT_MAX; }

    /** A the machine epsilon.  */
    __host__ __device__ static constexpr type epsilon() noexcept { return FLT_EPSILON; }
};

template <>
struct numeric_limits<double> : public numeric_limits_base<double> {
    /** The minimum finite value, or for floating types with
      denormalization, the minimum positive normalized value.  */
    __host__ __device__ static constexpr type min() noexcept { return DBL_MIN; }

    /** The maximum finite value.  */
    __host__ __device__ static constexpr type max() noexcept { return DBL_MAX; }

    /** A finite value x such that there is no other finite value y
     *  where y < x.  */
    __host__ __device__ static constexpr type lowest() noexcept { return -DBL_MAX; }

    /** A the machine epsilon.  */
    __host__ __device__ static constexpr type epsilon() noexcept { return DBL_EPSILON; }
};

template <>
struct numeric_limits<long double> : public numeric_limits_base<long double> {
    /** The minimum finite value, or for floating types with
      denormalization, the minimum positive normalized value.  */
    __host__ __device__ static constexpr type min() noexcept { return LDBL_MIN; }

    /** The maximum finite value.  */
    __host__ __device__ static constexpr type max() noexcept { return LDBL_MAX; }

    /** A finite value x such that there is no other finite value y
     *  where y < x.  */
    __host__ __device__ static constexpr type lowest() noexcept { return -LDBL_MAX; }

    /** A the machine epsilon.  */
    __host__ __device__ static constexpr type epsilon() noexcept { return LDBL_EPSILON; }
};
}  // namespace cuda
