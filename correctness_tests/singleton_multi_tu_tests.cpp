#include <gtest/gtest.h>

#include "static_test_lib/singleton_multi_tu_wrapper.h"

// These tests force gpu_singleton<test_singleton_payload>::write_instance and
// ::read_instance to be instantiated in two distinct CUDA translation units
// (singleton_multi_tu_wrapper_a.cu and _b.cu) linked into the same executable.
// That's the exact pattern that previously triggered
//   "CUDA API Error: Duplicate entry kernels named ... detected"
// from compute-sanitizer, because each TU emitted its own
// __cudaRegisterFunction call for the same mangled kernel name.
//
// Beyond exercising that path, the asserts verify the singleton property is
// preserved: a write from one TU must be visible to a read from the other.

TEST(SingletonMultiTU, WriteFromAReadFromB) {
    test_singleton_payload val{0xCAFEBABEull, 0xDEADBEEFull};
    tu_a_write_singleton(val);
    auto out = tu_b_read_singleton();
    EXPECT_EQ(out.a, val.a);
    EXPECT_EQ(out.b, val.b);
}

TEST(SingletonMultiTU, WriteFromBReadFromA) {
    test_singleton_payload val{0x1234ull, 0x5678ull};
    tu_b_write_singleton(val);
    auto out = tu_a_read_singleton();
    EXPECT_EQ(out.a, val.a);
    EXPECT_EQ(out.b, val.b);
}

TEST(SingletonMultiTU, AlternatingWritesShareStorage) {
    test_singleton_payload v1{1ull, 2ull};
    tu_a_write_singleton(v1);
    {
        auto seen = tu_b_read_singleton();
        EXPECT_EQ(seen.a, v1.a);
        EXPECT_EQ(seen.b, v1.b);
    }

    test_singleton_payload v2{3ull, 4ull};
    tu_b_write_singleton(v2);
    {
        auto seen = tu_a_read_singleton();
        EXPECT_EQ(seen.a, v2.a);
        EXPECT_EQ(seen.b, v2.b);
    }
}
