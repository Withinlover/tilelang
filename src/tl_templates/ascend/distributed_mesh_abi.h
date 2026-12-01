#pragma once

#include "distributed_mesh_record.h"

// Instantiate the same Get/Wait engine with a rank-indexed window table.
// The original two-rank ABI remains the default for existing exports.
#define TL_DIST_P0_UB_MEM_MESH
#include "distributed_p0_aiv_ub_mem.h"
#undef TL_DIST_P0_UB_MEM_MESH
