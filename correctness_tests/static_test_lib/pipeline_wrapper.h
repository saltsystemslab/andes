#ifndef PIPELINE_WRAPPER_H
#define PIPELINE_WRAPPER_H

// Device-resident staged pipeline: pipeline(exec).stage(..).until(..).run(seed).
// Each returns 1 on success, 0 on failure.
extern "C" {
    int test_pipeline_two_stage_value();   // (x+1)*2 until >=100 -> 126
    int test_pipeline_single_stage();      // x+1 until >=5 -> 5
    int test_pipeline_shared_state();      // carry a device int*, mutate in place
}

#endif // PIPELINE_WRAPPER_H
