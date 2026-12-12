#pragma once
#include "common.h"

namespace v4 { class InputStaging; }
namespace v5 { struct Workspace; }
namespace v6 { struct Workspace; }

PipelineResult run_v0(const Image &, const Image &, const Params &);
PipelineResult run_v1(const Image &, const Image &, const Params &);
PipelineResult run_v2(const Image &, const Image &, const Params &);
PipelineResult run_v3(const Image &, const Image &, const Params &);
PipelineResult run_v4(const Image &, const Image &, const Params &, v4::InputStaging &);
PipelineResult run_v5(const Image &, const Image &, const Params &, v5::Workspace &, Image);
PipelineResult run_v6(const Image &, const Image &, const Params &, v6::Workspace &, Image);
