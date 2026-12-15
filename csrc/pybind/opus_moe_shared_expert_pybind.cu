// SPDX-License-Identifier: MIT
// Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
#include "rocm_ops.hpp"
#include "aiter_stream.h"
#include "opus_moe_shared_expert.h"

PYBIND11_MODULE(AITER_EXTENSION_NAME, m)
{
    AITER_SET_STREAM_PYBIND
    m.def("opus_moe_shared_expert_act", &opus_moe_shared_expert_act, py::arg("h"), py::arg("a"));
    m.def("opus_moe_shared_expert_act_bwd", &opus_moe_shared_expert_act_bwd, py::arg("da"), py::arg("h"),
          py::arg("dh"));
}
