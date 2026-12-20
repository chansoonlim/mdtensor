/**
 * @file
 * @brief Check overload resolution with the standalone solve header.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include <cmath>
#include <type_traits>

#ifndef MDTENSOR_USE_SINGLE_HEADER
#include "mdtensor/linalg/solve.hpp"

namespace {
// Including solve alone must not bring the public tensor sqrt into scope.
using namespace mdtensor;
#if defined(__GLIBCXX__)
// libstdc++ exposes the global C function via <cmath>. This call
// silently changed from double to float with the public tensor overload.
static_assert(std::is_same_v<decltype(sqrt(static_cast<unsigned short>(2))),
                             double>);
#endif
using namespace std;
static_assert(std::is_same_v<decltype(sqrt(static_cast<unsigned short>(2))),
                             double>);
} // namespace
#endif
