// Copyright 2023-2024 SGLang Team
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// ==============================================================================

#pragma once

#ifdef USE_NVTX
#include <nvToolsExt.h>

// NVTX Range macros for easy profiling
#define NVTX_RANGE_PUSH(name) nvtxRangePushA(name)
#define NVTX_RANGE_POP() nvtxRangePop()

// NVTX colors for different categories
#define NVTX_COLOR_ATTENTION 0xFF00FF00    // Green
#define NVTX_COLOR_MOE 0xFFFF0000           // Red
#define NVTX_COLOR_GEMM 0xFF0000FF          // Blue
#define NVTX_COLOR_ELEMENTWISE 0xFFFFFF00  // Yellow
#define NVTX_COLOR_QUANTIZATION 0xFFFF00FF // Magenta
#define NVTX_COLOR_ALLREDUCE 0xFF00FFFF    // Cyan
#define NVTX_COLOR_MEMORY 0xFFFFA500       // Orange
#define NVTX_COLOR_OTHER 0xFFC0C0C0        // Silver

// NVTX Range with color
#define NVTX_RANGE_PUSH_COLOR(name, color) do { \
    nvtxEventAttributes_t eventAttrib = {0}; \
    eventAttrib.version = NVTX_VERSION; \
    eventAttrib.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE; \
    eventAttrib.colorType = NVTX_COLOR_ARGB; \
    eventAttrib.color = color; \
    eventAttrib.messageType = NVTX_MESSAGE_TYPE_ASCII; \
    eventAttrib.message.ascii = name; \
    nvtxRangePushEx(&eventAttrib); \
} while(0)

// Category-specific macros
#define NVTX_ATTENTION_RANGE(name) NVTX_RANGE_PUSH_COLOR(name, NVTX_COLOR_ATTENTION)
#define NVTX_MOE_RANGE(name) NVTX_RANGE_PUSH_COLOR(name, NVTX_COLOR_MOE)
#define NVTX_GEMM_RANGE(name) NVTX_RANGE_PUSH_COLOR(name, NVTX_COLOR_GEMM)
#define NVTX_ELEMENTWISE_RANGE(name) NVTX_RANGE_PUSH_COLOR(name, NVTX_COLOR_ELEMENTWISE)
#define NVTX_QUANTIZATION_RANGE(name) NVTX_RANGE_PUSH_COLOR(name, NVTX_COLOR_QUANTIZATION)
#define NVTX_ALLREDUCE_RANGE(name) NVTX_RANGE_PUSH_COLOR(name, NVTX_COLOR_ALLREDUCE)
#define NVTX_MEMORY_RANGE(name) NVTX_RANGE_PUSH_COLOR(name, NVTX_COLOR_MEMORY)

// RAII-style NVTX range guard
class NvtxRangeGuard {
public:
    explicit NvtxRangeGuard(const char* name) {
        NVTX_RANGE_PUSH(name);
    }

    NvtxRangeGuard(const char* name, uint32_t color) {
        NVTX_RANGE_PUSH_COLOR(name, color);
    }

    ~NvtxRangeGuard() {
        NVTX_RANGE_POP();
    }

    // Disable copy and move
    NvtxRangeGuard(const NvtxRangeGuard&) = delete;
    NvtxRangeGuard& operator=(const NvtxRangeGuard&) = delete;
    NvtxRangeGuard(NvtxRangeGuard&&) = delete;
    NvtxRangeGuard& operator=(NvtxRangeGuard&&) = delete;
};

// Scoped NVTX range
#define NVTX_SCOPED_RANGE(name) NvtxRangeGuard _nvtx_guard_##__LINE__(name)
#define NVTX_SCOPED_RANGE_COLOR(name, color) NvtxRangeGuard _nvtx_guard_##__LINE__(name, color)

#else  // !USE_NVTX

// No-op macros when NVTX is disabled
#define NVTX_RANGE_PUSH(name) ((void)0)
#define NVTX_RANGE_POP() ((void)0)
#define NVTX_RANGE_PUSH_COLOR(name, color) ((void)0)
#define NVTX_ATTENTION_RANGE(name) ((void)0)
#define NVTX_MOE_RANGE(name) ((void)0)
#define NVTX_GEMM_RANGE(name) ((void)0)
#define NVTX_ELEMENTWISE_RANGE(name) ((void)0)
#define NVTX_QUANTIZATION_RANGE(name) ((void)0)
#define NVTX_ALLREDUCE_RANGE(name) ((void)0)
#define NVTX_MEMORY_RANGE(name) ((void)0)
#define NVTX_SCOPED_RANGE(name) ((void)0)
#define NVTX_SCOPED_RANGE_COLOR(name, color) ((void)0)

class NvtxRangeGuard {
public:
    explicit NvtxRangeGuard(const char*) {}
    NvtxRangeGuard(const char*, uint32_t) {}
};

#endif  // USE_NVTX
