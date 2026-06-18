#include <gtest/gtest.h>
#include "static_test_lib/flow_dump_wrapper.h"

#include <string>

namespace {

// Render one of the wrapper's flows into a std::string.
std::string render(std::size_t (*fn)(char*, std::size_t)) {
    char buf[8192];
    std::size_t n = fn(buf, sizeof(buf));
    return std::string(buf, n);
}

bool contains(const std::string& hay, const std::string& needle) {
    return hay.find(needle) != std::string::npos;
}

} // namespace

class FlowDumpTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() { andes_init(); }
    static void TearDownTestSuite() { andes_close(); }
    void SetUp() override { init_flow_dump_allocator(); }
    void TearDown() override { cleanup_flow_dump_allocator(); }
};

// A four-op chain: transform → filter → transform → reduce.
TEST_F(FlowDumpTest, TransformFilterReduceStructure) {
    std::string dot = render(&dump_transform_filter_reduce);

    // Valid DOT envelope.
    EXPECT_TRUE(contains(dot, "digraph andes_flow {"));
    EXPECT_TRUE(contains(dot, "rankdir=LR;"));
    EXPECT_TRUE(contains(dot, "}"));

    // One node per operator, labeled with its op type.
    EXPECT_TRUE(contains(dot, "TRANSFORM"));
    EXPECT_TRUE(contains(dot, "FILTER"));
    EXPECT_TRUE(contains(dot, "REDUCE"));

    // Functor type names show up in labels.
    EXPECT_TRUE(contains(dot, "AddOne"));
    EXPECT_TRUE(contains(dot, "IsEven"));
    EXPECT_TRUE(contains(dot, "MulTwo"));

    // Linear edge chain exists (at least the first hop).
    EXPECT_TRUE(contains(dot, "n0 -> n1"));
}

// Two adjacent transforms are both fusable → a fusion cluster is emitted.
TEST_F(FlowDumpTest, AdjacentFusablesGetCluster) {
    std::string dot = render(&dump_two_fused_transforms);
    EXPECT_TRUE(contains(dot, "subgraph cluster_0 {"));
    EXPECT_TRUE(contains(dot, "label=\"fused\""));
    EXPECT_TRUE(contains(dot, "n0 -> n1"));
    // Both nodes are inside the cluster.
    EXPECT_TRUE(contains(dot, "TRANSFORM"));
}

// A single non-fusable op produces no fusion cluster.
TEST_F(FlowDumpTest, SingleNonFusableHasNoCluster) {
    std::string dot = render(&dump_single_for_each);
    EXPECT_TRUE(contains(dot, "FOR_EACH"));
    EXPECT_FALSE(contains(dot, "subgraph cluster_"));
    // ForEach functor name is rendered via the holder's `lambda` member.
    EXPECT_TRUE(contains(dot, "ForEachN"));
}

// Empty flow still emits a well-formed graph with a placeholder node.
TEST_F(FlowDumpTest, EmptyFlow) {
    std::string dot = render(&dump_empty_flow);
    EXPECT_TRUE(contains(dot, "digraph andes_flow {"));
    EXPECT_TRUE(contains(dot, "empty flow"));
}

// The FinalizedFlowWithResult::dump() path delegates to flow::dump().
TEST_F(FlowDumpTest, FinalizedFlowDelegates) {
    std::string dot = render(&dump_finalized_flow);
    EXPECT_TRUE(contains(dot, "digraph andes_flow {"));
    EXPECT_TRUE(contains(dot, "TRANSFORM"));
    EXPECT_TRUE(contains(dot, "AddOne"));
    EXPECT_TRUE(contains(dot, "MulTwo"));
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
