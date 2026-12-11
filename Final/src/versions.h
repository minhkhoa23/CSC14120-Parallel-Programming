#pragma once
#include "common.h"

namespace v4 { class InputStaging; }

PipelineResult run_v0(const Image &, const Image &, const Params &);
PipelineResult run_v1(const Image &, const Image &, const Params &);
PipelineResult run_v2(const Image &, const Image &, const Params &);
PipelineResult run_v3(const Image &, const Image &, const Params &);
PipelineResult run_v4(const Image &, const Image &, const Params &, v4::InputStaging &);
