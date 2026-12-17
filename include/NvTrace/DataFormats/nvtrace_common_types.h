/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include <NvTrace/DataFormats/nvtrace_compiler_compatibility.h>


NVTRACE_SUPPRESS_WARNINGS()
#ifdef __cplusplus
extern "C" {
#endif


/// Bitfield macros
#define NVTRACE_FIELD_RANGE_START(field) (0?field)
#define NVTRACE_FIELD_RANGE_END(field) (1?field)
#define NVTRACE_FIELD_RANGE_SIZE(field) (NVTRACE_FIELD_RANGE_END(field) - NVTRACE_FIELD_RANGE_START(field) + 1)
#define NVTRACE_FIELD_SHIFT(field) NVTRACE_FIELD_RANGE_START(field)
#define NVTRACE_FIELD_MASK32_UNSHIFTED(field) (0xFFFFFFFF >> (32 - NVTRACE_FIELD_RANGE_SIZE(field)))
#define NVTRACE_FIELD_MASK32(field) (NVTRACE_FIELD_MASK32_UNSHIFTED(field) << NVTRACE_FIELD_SHIFT(field))
#define NVTRACE_FIELD_MASK64_UNSHIFTED(field) (0xFFFFFFFFFFFFFFFF >> (64 - NVTRACE_FIELD_RANGE_SIZE(field)))
#define NVTRACE_FIELD_MASK64(field) (NVTRACE_FIELD_MASK64_UNSHIFTED(field) << NVTRACE_FIELD_SHIFT(field))

#define NVTRACE_GETFIELD32(reg, field) (((reg) & NVTRACE_FIELD_MASK32(field)) >> NVTRACE_FIELD_SHIFT(field))
#define NVTRACE_SETFIELD32_UNCHECKED(reg, field, val) (((reg) & ~NVTRACE_FIELD_MASK32(field)) | (((uint32_t)(val)) << NVTRACE_FIELD_SHIFT(field)))
#define NVTRACE_SETFIELD32(reg, field, val) NVTRACE_SETFIELD32_UNCHECKED(reg, field, (val) & NVTRACE_FIELD_MASK32_UNSHIFTED(field))

#define NVTRACE_GETFIELD64(reg, field) (((reg) & NVTRACE_FIELD_MASK64(field)) >> NVTRACE_FIELD_SHIFT(field))
#define NVTRACE_SETFIELD64_UNCHECKED(reg, field, val) (((reg) & ~NVTRACE_FIELD_MASK64(field)) | (((uint64_t)(val)) << NVTRACE_FIELD_SHIFT(field)))
#define NVTRACE_SETFIELD64(reg, field, val) NVTRACE_SETFIELD64_UNCHECKED(reg, field, (val) & NVTRACE_FIELD_MASK64_UNSHIFTED(field))

/// Size calculation for consistent struct versioning
#define NVTRACE_FIELD_END_OFFSET(type_, lastfield_) ((uint32_t)(offsetof(type_, lastfield_) + sizeof(((type_*)0)->lastfield_)))
#define NVTRACE_FIELD_EXISTS(pObject_, field_) ((pObject_)->structSize >= (const size_t)((const uint8_t*)(&(pObject_)->field_) + sizeof((pObject_)->field_) - (const uint8_t*)(pObject_)))

/// The size of a typical CPU cacheline.
/// Used to separate non-volatile data from volatile data.
#define NVTRACE_CPU_CACHELINE_SIZE 64


/// Non-owning, read-only view of a contiguous sequence of bytes.
typedef struct NvTrace_ByteSpan
{
    const uint8_t* pData;
    size_t size;
} NvTrace_ByteSpan;


/// https://en.wikipedia.org/wiki/Universally_unique_identifier
/// The bytes are stored in canonical RFC 9562 (formerly RFC 4122) order, most significant byte of
/// each field first, so they match the GPU UUIDs reported by CUDA/RM and printed by nvidia-smi.
typedef struct NVTRACE_UUID
{
    uint8_t bytes[16];
} NVTRACE_UUID;

#define NVTRACE_BYTE(value_) ((uint8_t)(value_ & 0xff))

// clang-format off
/// Macro NVTRACE_UUID_VALUE.
/// The parameters use the "int-short-short-char[8]" style, for example:
///
///   0x2446054, 0xbb8e, 0x4b2f, 0x8b, 0xfc, 0xa4, 0xfe, 0x44, 0x9, 0x8f, 0xb8
///
/// To use one of these with NvTrace, copy/paste the numeric arguments into NVTRACE_UUID_VALUE.
///
///   NVTRACE_WEAK_SYMBOL extern const NVTRACE_UUID <<name>> =
///       NVTRACE_UUID_VALUE(0x2446054, 0xbb8e, 0x4b2f, 0x8b, 0xfc, 0xa4, 0xfe, 0x44, 0x9, 0x8f, 0xb8);
///
#define NVTRACE_UUID_VALUE(a, b, c, d0, d1, d2, d3, d4, d5, d6, d7)                           \
    {{                                                                                      \
        NVTRACE_BYTE((a) >> 24), NVTRACE_BYTE((a) >> 16), NVTRACE_BYTE((a) >> 8), NVTRACE_BYTE(a),  \
        NVTRACE_BYTE((b) >> 8), NVTRACE_BYTE(b),                                                \
        NVTRACE_BYTE((c) >> 8), NVTRACE_BYTE(c),                                                \
        NVTRACE_BYTE(d0),                                                                     \
        NVTRACE_BYTE(d1),                                                                     \
        NVTRACE_BYTE(d2),                                                                     \
        NVTRACE_BYTE(d3),                                                                     \
        NVTRACE_BYTE(d4),                                                                     \
        NVTRACE_BYTE(d5),                                                                     \
        NVTRACE_BYTE(d6),                                                                     \
        NVTRACE_BYTE(d7)                                                                      \
    }}
// clang-format on

NVTRACE_WEAK_CONST NVTRACE_UUID NVTRACE_NIL_UUID = NVTRACE_UUID_VALUE(0x00000000, 0x0000, 0x0000, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00);
NVTRACE_WEAK_CONST NVTRACE_UUID NVTRACE_MAX_UUID = NVTRACE_UUID_VALUE(0xFFFFFFFF, 0xFFFF, 0xFFFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF);


/// Locally unique identifier. Unique only within a single machine and nvidia-nsight-perf service instance.
typedef uint64_t NVTRACE_LUID;

NVTRACE_WEAK_CONST NVTRACE_LUID NVTRACE_NIL_LUID = 0;
NVTRACE_WEAK_CONST NVTRACE_LUID NVTRACE_MAX_LUID = UINT64_MAX;


/// Uniquely identifies an event or table-entry within a state space.
/// Version safety: This type will always be 64 bits.
typedef uint64_t NvTrace_CorrelationId;

NVTRACE_WEAK_CONST NvTrace_CorrelationId NVTRACE_NO_CORRELATION_ID = 0;


#if defined(__linux__)
/// https://en.wikipedia.org/wiki/Process_identifier4
typedef int NVTRACE_PID;
#endif

/// Identity of a Linux namespace: the (device, inode) of /proc/<pid>/ns/<type>. Both 0 if unavailable.
typedef struct NvTrace_LinuxNamespaceId
{
    uint64_t inode;
    uint64_t device;
} NvTrace_LinuxNamespaceId;


#if defined(__linux__)
/// OS object identifier.
typedef int NvTrace_OsObjectIdentifier;
NVTRACE_WEAK_CONST NvTrace_OsObjectIdentifier NVTRACE_INVALID_OS_OBJECT_IDENTIFIER = -1;
#endif


#if defined(__linux__)
/// Waitable OS handle.
typedef int NvTrace_WaitableOsHandle;
NVTRACE_WEAK_CONST NvTrace_WaitableOsHandle NVTRACE_INVALID_WAITABLE_OS_HANDLE = -1;
#endif


/// \brief Provider's overall status.
///
/// These can be rolled up, with a trump order of
///     uninitialized < armed < measuring < recovering < faulted
enum NvTrace_ProviderStatus
{
    /// The initial state of a provider.  Observers never see this.
    NvTrace_ProviderStatus_uninitialized = 0,

    /// The provider is ready to be activated, but no output is flowing.
    NvTrace_ProviderStatus_armed = 100,

    /// Output is flowing into circular buffers.
    NvTrace_ProviderStatus_measuring = 200,

    /// An internal error has occurred, but recovery is in progress.
    NvTrace_ProviderStatus_recovering = 300,

    /// An irrecoverable error has occurred.
    NvTrace_ProviderStatus_faulted = 400,

    /// The provider is paused, yielding to another tool (like Nsight/CUPTI).
    NvTrace_ProviderStatus_yielding = 500,

    NvTrace_ProviderStatus_FORCE_INT = 0x7fffffff
};

/// \brief Semantic version
struct NvTrace_SemVer
{
    uint32_t major;
    uint32_t minor;
    uint32_t patch;
};

struct NvTrace_CudaAttribute
{
    uint32_t key;
    int32_t value;
};

struct NvTrace_GPU_DeviceInfo
{
    /// Uniquely identifies the GPU or MIG.
    NVTRACE_UUID gpuUuid;
    /// The chip name, like "gb100" or "gb203". Always 5 characters.
    char chipName[8];
    /// The device name, like "NVIDIA RTX 5080".
    char deviceName[64];
};
#define NvTrace_GPU_DeviceInfo_MINOR_VERSION_A NVTRACE_FIELD_END_OFFSET(struct NvTrace_GPU_DeviceInfo, deviceName)


/// \brief Descriptor for a single CPU timing code location.
struct NvTrace_CpuTimingDescriptor
{
    /// Name of the code location being timed.
    char name[64];
    /// The number of bits the TSC was preshifted before exponentiation;
    /// used in post-processing to calculate histogram bucket splits.
    uint32_t preshift;
};
#define NvTrace_CpuTimingDescriptor_MINOR_VERSION_A NVTRACE_FIELD_END_OFFSET(NvTrace_CpuTimingDescriptor, preshift)

#define NVTRACE_TIMING_HISTOGRAM_COUNT 64

/// \brief Timing values for a single CPU code location.
struct NvTrace_CpuTimingEntry
{
    /// A timing histogram, where each bucket index = log(duration >> preshift, 2^(1/3)).
    uint64_t durationHistogram[NVTRACE_TIMING_HISTOGRAM_COUNT];
};
#define NvTrace_CpuTimingEntry_MINOR_VERSION_A NVTRACE_FIELD_END_OFFSET(struct NvTrace_CpuTimingEntry, durationHistogram)


// TODO: move these NvTrace_GPU_Provider_* types to a more specific header: nvtrace_gpu_provider_lifecycle.h

enum NvTrace_GPU_Provider_PauseReason
{
    NvTrace_GPU_Provider_PauseReason_None = 0,
    /// An internal, non-recoverable error occurred.
    NvTrace_GPU_Provider_PauseReason_InternalError = 1,
    /// The GPU hardware stopped producing samples.
    NvTrace_GPU_Provider_PauseReason_Unknown = 2,
    /// Suspected invalid access within a CUDA kernel or memcpy.
    NvTrace_GPU_Provider_PauseReason_FaultedContext = 3,
    /// An explicit manual-reset command was received.
    NvTrace_GPU_Provider_PauseReason_ManualReset = 4,
    /// A user of the PerfWorks API (Nsight/CUPTI) requested this.
    NvTrace_GPU_Provider_PauseReason_YieldedToTools = 5,
    // extend this enum here to keep binary compatibility
    NvTrace_GPU_Provider_PauseReason_COUNT,
    NvTrace_GPU_Provider_PauseReason_FORCEINT = 0x7fffffff
};

enum NvTrace_GPU_Provider_ResumePhase
{
    NvTrace_GPU_Provider_ResumePhase_Invalid = 0,
    NvTrace_GPU_Provider_ResumePhase_Started = 1,
    NvTrace_GPU_Provider_ResumePhase_Failed = 2,
    NvTrace_GPU_Provider_ResumePhase_Succeeded = 3,
    // extend this enum here to keep binary compatibility
    NvTrace_GPU_Provider_ResumePhase_COUNT,
    NvTrace_GPU_Provider_ResumePhase_FORCEINT = 0x7fffffff
};

enum NvTrace_GPU_Provider_ResumeFailureReason
{
    NvTrace_GPU_Provider_ResumeFailureReason_None = 0,
    /// Generic error, if a more specific reason is not available.
    NvTrace_GPU_Provider_ResumeFailureReason_Unknown,
    /// GPU Profiler Permissions were not granted by the sysadmin.  See https://developer.nvidia.com/ERR_NVGPUCTRPERM
    NvTrace_GPU_Provider_ResumeFailureReason_InsufficientPrivilege,
    /// Another tool has exclusively acquired the GPU counter hardware.
    NvTrace_GPU_Provider_ResumeFailureReason_ResourceInUse,
    /// The installed CUDA or kernel driver is incompatible with this provider.
    NvTrace_GPU_Provider_ResumeFailureReason_InsufficientDriverVersion,
    // extend this enum here to keep binary compatibility
    NvTrace_GPU_Provider_ResumeFailureReason_COUNT,
    NvTrace_GPU_Provider_ResumeFailureReason_FORCEINT = 0x7fffffff
};

enum NvTrace_GPU_Provider_LifecycleEventType
{
    NvTrace_GPU_Provider_LifecycleEventType_Invalid = 0,
    /// The provider was paused.  See NvTrace_GPU_Provider_PauseReason.
    NvTrace_GPU_Provider_LifecycleEventType_Pause = 1,
    /// The provider resume has started, failed, or succeeded.  See NvTrace_GPU_Provider_ResumePhase.
    NvTrace_GPU_Provider_LifecycleEventType_Resume = 2,
    // extend this enum here to keep binary compatibility

    NvTrace_GPU_Provider_LifecycleEventType_COUNT,
    NvTrace_GPU_Provider_LifecycleEventType_FORCEINT = 0x7fffffff
};

struct NvTrace_GPU_Provider_LifecycleEvent_Pause
{
    uint64_t pauseTimestampTsc;

    enum NvTrace_GPU_Provider_PauseReason pauseReason;
};
#define NvTrace_GPU_Provider_LifecycleEvent_Pause_MINOR_VERSION_A NVTRACE_FIELD_END_OFFSET(struct NvTrace_GPU_Provider_LifecycleEvent_Pause, pauseReason)

struct NvTrace_GPU_Provider_LifecycleEvent_Resume
{
    uint64_t resumeTimestampTsc;

    enum NvTrace_GPU_Provider_PauseReason pauseReason;
    enum NvTrace_GPU_Provider_ResumePhase resumePhase;
    uint32_t retryCount;
    enum NvTrace_GPU_Provider_ResumeFailureReason resumeFailureReason;
};
#define NvTrace_GPU_Provider_LifecycleEvent_Resume_MINOR_VERSION_A NVTRACE_FIELD_END_OFFSET(struct NvTrace_GPU_Provider_LifecycleEvent_Resume, resumeFailureReason)

#ifdef __cplusplus
} // extern "C"
#endif
NVTRACE_RESTORE_WARNINGS()
