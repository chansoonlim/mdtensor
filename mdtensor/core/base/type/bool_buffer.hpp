/**
 * @file
 * @brief Contiguous Boolean storage for dynamic mdarrays.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <type_traits>
#include <utility>
#include <vector>

namespace mdtensor::core {

// mdspan needs real bool objects and a bool* data handle. std::vector<bool>
// uses proxy references. Owning the array directly keeps this constexpr in
// C++20, where std::unique_ptr<bool[]> is not yet constexpr.
class bool_buffer {
  public:
    using value_type = bool;
    using size_type = std::size_t;
    using pointer = bool *;
    using const_pointer = const bool *;
    using reference = bool &;
    using const_reference = const bool &;
    using iterator = pointer;
    using const_iterator = const_pointer;

    constexpr bool_buffer() noexcept = default;

    constexpr explicit bool_buffer(size_type size)
        : data_(size ? new bool[size]{} : nullptr), size_(size) {}

    constexpr bool_buffer(std::initializer_list<bool> values)
        : bool_buffer(values.size()) {
        std::copy(values.begin(), values.end(), data_);
    }

    // Accept the byte vectors used by earlier dynamic Boolean tensors.
    template <typename T>
        requires(std::is_same_v<T, std::int8_t> || std::is_same_v<T, bool>)
    constexpr bool_buffer(const std::vector<T> &values)
        : bool_buffer(values.size()) {
        std::copy(values.begin(), values.end(), data_);
    }

    constexpr bool_buffer(const bool_buffer &other) : bool_buffer(other.size_) {
        std::copy_n(other.data_, size_, data_);
    }

    constexpr bool_buffer(bool_buffer &&other) noexcept { swap(other); }

    constexpr bool_buffer &operator=(const bool_buffer &other) {
        if (this != &other) {
            if (size_ == other.size_) {
                std::copy_n(other.data_, size_, data_);
            } else {
                bool_buffer(other).swap(*this);
            }
        }
        return *this;
    }

    constexpr bool_buffer &operator=(bool_buffer &&other) noexcept {
        bool_buffer(std::move(other)).swap(*this);
        return *this;
    }

    constexpr ~bool_buffer() { delete[] data_; }

    constexpr void swap(bool_buffer &other) noexcept {
        std::swap(data_, other.data_);
        std::swap(size_, other.size_);
    }

    [[nodiscard]] constexpr size_type size() const noexcept { return size_; }
    [[nodiscard]] constexpr bool empty() const noexcept { return size_ == 0; }

    [[nodiscard]] constexpr pointer data() noexcept { return data_; }
    [[nodiscard]] constexpr const_pointer data() const noexcept {
        return data_;
    }

    constexpr reference operator[](size_type i) noexcept { return data_[i]; }
    constexpr const_reference operator[](size_type i) const noexcept {
        return data_[i];
    }

    constexpr iterator begin() noexcept { return data_; }
    constexpr const_iterator begin() const noexcept { return data_; }
    constexpr iterator end() noexcept { return data_ + size_; }
    constexpr const_iterator end() const noexcept { return data_ + size_; }

  private:
    pointer data_ = nullptr;
    size_type size_ = 0;
};

} // namespace mdtensor::core
