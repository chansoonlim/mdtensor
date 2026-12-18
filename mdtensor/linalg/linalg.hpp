/**
 * @file
 * @brief Linear algebra module includes for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include "cholesky.hpp"
#include "dot.hpp"
#include "inv.hpp"
#include "lu.hpp"
#include "matmul.hpp"
#include "matvec.hpp"
#include "norm.hpp"
#include "solve.hpp"
#include "vecmat.hpp"

namespace mdtensor {

using linalg::dot;
using linalg::matmul;
using linalg::matvec;
using linalg::vecmat;

} // namespace mdtensor
