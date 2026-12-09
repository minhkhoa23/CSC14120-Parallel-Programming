#pragma once
#include "common.h"

PipelineResult run_v1(const Image &, const Image &, const Params &);
PipelineResult run_v2(const Image &, const Image &, const Params &);
std::string gpu_name_v1();
