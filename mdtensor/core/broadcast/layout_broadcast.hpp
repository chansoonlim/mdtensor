/**
 * @file
 * @brief Read-only views with repeated axes.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <array>
#include <concepts>
#include <cstddef>
#include <type_traits>

#include "../base/base.hpp"

namespace mdtensor::core::detail {

// layout_stride requires positive strides and promises uniqueness. In a
// broadcast view, zero strides repeat a unique (possibly padded) source.
// Only the remaining axes contribute to the physical span.
struct layout_broadcast {
    template <class Extents> class mapping {
      public:
        using extents_type = Extents;
        using index_type = typename Extents::index_type;
        using size_type = typename Extents::size_type;
        using rank_type = typename Extents::rank_type;
        using layout_type = layout_broadcast;
        using strides_type = std::array<index_type, Extents::rank()>;

        constexpr mapping() = default;
        constexpr mapping(const Extents &shape, const strides_type &strides)
            : shape_(shape), strides_(strides) {}

        // Alias snapshots retain the view type but own a packed copy.
        constexpr explicit mapping(
            const stdex::layout_right::mapping<Extents> &m)
            : shape_(m.extents()) {
            if constexpr (Extents::rank() > 0) {
                for (rank_type i = 0; i < Extents::rank(); ++i) {
                    strides_[i] = m.stride(i);
                }
            }
        }

        constexpr const Extents &extents() const noexcept { return shape_; }
        constexpr index_type stride(rank_type i) const noexcept {
            return strides_[i];
        }
        constexpr strides_type strides() const noexcept { return strides_; }

        template <class... I>
            requires(sizeof...(I) == Extents::rank())
        constexpr index_type operator()(I... indices) const noexcept {
            const strides_type coords{static_cast<index_type>(indices)...};
            index_type offset = 0;
            for (rank_type i = 0; i < Extents::rank(); ++i) {
                offset += coords[i] * strides_[i];
            }
            return offset;
        }

        constexpr index_type required_span_size() const noexcept {
            index_type n = 1;
            for (rank_type i = 0; i < Extents::rank(); ++i) {
                if (shape_.extent(i) == 0) {
                    return 0;
                }
                n += (shape_.extent(i) - 1) * strides_[i];
            }
            return n;
        }

        static constexpr bool is_always_unique() noexcept {
            return Extents::rank() == 0;
        }
        static constexpr bool is_always_exhaustive() noexcept {
            return Extents::rank() == 0;
        }
        static constexpr bool is_always_strided() noexcept { return true; }
        static constexpr bool is_strided() noexcept { return true; }

        constexpr bool is_unique() const noexcept {
            bool unique = true;
            for (rank_type i = 0; i < Extents::rank(); ++i) {
                if (shape_.extent(i) == 0) {
                    return true;
                }
                if (shape_.extent(i) > 1 && strides_[i] == 0) {
                    unique = false;
                }
            }
            return unique;
        }

        constexpr bool is_exhaustive() const noexcept {
            const auto span = required_span_size();
            if (span == 0) {
                return true;
            }
            index_type distinct = 1;
            for (rank_type i = 0; i < Extents::rank(); ++i) {
                if (strides_[i] != 0) {
                    distinct *= shape_.extent(i);
                }
            }
            return distinct == span;
        }

        constexpr bool operator==(const mapping &) const = default;

        // Kokkos submdspan passes canonical indices, full extents and
        // extent_slice objects. Keep static extents, including on subviews.
        template <class... Slice>
        friend constexpr auto submdspan_mapping(const mapping &m,
                                                Slice... slices) {
            auto shape = stdex::subextents(m.extents(), slices...);
            using result_t = mapping<decltype(shape)>;
            typename result_t::strides_type strides{};
            std::size_t offset = 0;

            if constexpr (sizeof...(Slice) > 0) {
                rank_type src = 0, dst = 0;
                bool at_end = false;
                const auto slice_axis = [&](const auto &s) {
                    using S = std::remove_cvref_t<decltype(s)>;
                    const auto pitch = static_cast<std::size_t>(m.stride(src));
                    index_type start = 0;
                    if constexpr (std::is_convertible_v<S, index_type>) {
                        start = static_cast<index_type>(s);
                    } else if constexpr (std::same_as<S,
                                                      stdex::full_extent_t>) {
                        strides[dst++] = m.stride(src);
                    } else {
                        start = static_cast<index_type>(s.offset);
                        strides[dst++] = static_cast<index_type>(
                            pitch * static_cast<std::size_t>(s.stride));
                    }
                    at_end |= start == m.extents().extent(src++);
                    offset += pitch * static_cast<std::size_t>(start);
                };
                (slice_axis(slices), ...);
                if (at_end) {
                    offset = static_cast<std::size_t>(m.required_span_size());
                }
            }

            return stdex::submdspan_mapping_result<result_t>{
                result_t{shape, strides}, offset};
        }

      private:
        [[no_unique_address]] Extents shape_{};
        strides_type strides_{};
    };
};

// A contiguous range along the innermost axis can yield a padded submdspan.
template <typename Layout> inline constexpr bool is_padded_layout_v = false;

template <std::size_t P>
inline constexpr bool is_padded_layout_v<stdex::layout_left_padded<P>> = true;

template <std::size_t P>
inline constexpr bool is_padded_layout_v<stdex::layout_right_padded<P>> = true;

template <typename Layout>
concept zero_origin_layout =
    std::same_as<Layout, stdex::layout_right> ||
    std::same_as<Layout, stdex::layout_left> ||
    std::same_as<Layout, stdex::layout_stride> ||
    std::same_as<Layout, layout_broadcast> || is_padded_layout_v<Layout>;

} // namespace mdtensor::core::detail
