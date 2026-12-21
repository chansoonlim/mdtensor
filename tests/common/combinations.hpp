/**
 * @file
 * @brief Exercise the same operation with owned and caller-supplied results.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <gtest/gtest.h>

#ifdef MDTENSOR_USE_SINGLE_HEADER
#include "mdtensor.hpp"
#else
#include "mdtensor/core/base/alias.hpp"
#endif

namespace md_test {

// Pass the original arguments to the public API. In particular the first
// invocation actually omits out, and the tagged views borrow the same buffer.
// Reset any stateful test inputs in check before each invocation.
template <class Out, class Check> void for_each_output(Out &out, Check check) {
    {
        SCOPED_TRACE("fresh");
        check();
    }
    {
        SCOPED_TRACE("AUTO");
        check(out);
    }
    {
        SCOPED_TRACE("NO_ALIAS");
        check(mdtensor::noalias(out));
    }
    {
        SCOPED_TRACE("ALWAYS_COPY");
        check(mdtensor::always_copy(out));
    }
}

} // namespace md_test
