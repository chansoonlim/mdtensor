/**
 * @file
 * @brief Check overload resolution with the standalone inv header.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include <math.h>
#include <type_traits>

#ifndef MDTENSOR_USE_SINGLE_HEADER
#include "mdtensor/linalg/inv.hpp"

namespace {
// The C compatibility header also provides unqualified arithmetic overloads.
using namespace mdtensor;
static_assert(std::is_same_v<decltype(sqrt(2)), double>);
} // namespace
#endif
