# compression_demo.cu — Task Tracker

## DONE

### Core algorithms
- [x] **RLE** — CPU compress + GPU sequential decompress; handles partial last run, max-run cap (255)
- [x] **DELTA16** — CPU compress (first element as int32, subsequent as int16 deltas); GPU warp-parallel Hillis-Steele prefix scan with running-sum carry between chunks; fixed int16 overflow on first element
- [x] **NIBBLE PACK** — CPU bit-pack (4 bits/value); GPU strided parallel decompress using `.block<32>()` 
- [x] **LZ4-LITE** — CPU greedy back-reference compress (255-byte window, 4..18 byte matches); GPU sequential decompress; fixed repetition generator so avg repeat distance (~32 B) is within window

### Infrastructure
- [x] `BlockMeta` struct (comp_size + orig_size) per object
- [x] Device globals (`d_meta`, `d_comp`, `d_out`) set via `cudaMemcpyToSymbol`
- [x] `SpawnN` for_each helper to fan out N tasks
- [x] Generic `run_test()` runner: uploads data, warmup run, timed run, copies back, verifies byte-by-byte
- [x] `print_results()` table: ratio, GB/s throughput, PCIe savings vs direct transfer

### Correctness & safety
- [x] `N_QUEUES` derived at compile time: `ceil_log2(N_BLOCKS * MAX_BLOCK_SIZE) + 1` — stays correct if constants change
- [x] `static_assert(BLOCK_BYTES % 4 == 0)` — DELTA16 requires int32-aligned storage
- [x] `static_assert(BLOCK_I32 % MAX_BLOCK_SIZE == 0)` — warp scan must operate on complete 32-element chunks
- [x] `cudaMalloc` error checking with early exit and CUDA error string
- [x] Warmup run before timing — excludes JIT / first-launch overhead from reported numbers
- [x] `__restrict__` on `lz4lite_decompress_dev` src/dst — non-aliasing by construction, enables better codegen

---

## TODO

### Error checking (medium priority)
- [ ] Check return value of each `cudaMemcpyToSymbol` in `set_device_globals` — silent failures corrupt all subsequent tests
- [ ] Check return values of `cudaMemcpy` / `cudaMemset` calls inside `run_test` — 6 copies and 2 memsets are currently unchecked
- [ ] Check `cudaGetLastError()` after each `launch_fn(executor)` call to catch sticky GPU kernel errors
- [ ] Free partially-allocated device buffers on `cudaMalloc` failure — current code leaks the first/second allocation if the second/third fails

### Timing accuracy (low priority)
- [ ] Average timing over multiple iterations (e.g. 5 runs) to reduce scheduler noise; report min and mean
- [ ] Exclude `cudaDeviceSynchronize` from inside `launch_tasks` from timing if possible, or document that the reported time includes it

### Algorithm coverage (low priority)
- [ ] DELTA16: add a test with a decreasing sequence (negative deltas) to exercise the negative-delta path
- [ ] LZ4-LITE compressor: add explicit `out < MAX_COMP` guard to prevent write past compressed buffer on adversarial/incompressible input (current data is safe; guard makes it robust)
- [ ] Consider parallel RLE decompress: partition the compressed stream into N segments, decompress each segment independently — requires a two-pass format (offsets stored up-front) but would allow `.block<32>()` on RLE too

### Future algorithms (not started)
- [ ] **ANS / rANS** — asymmetric numeral systems; high ratio for non-uniform symbol distributions; complex but very GPU-friendly for decode
- [ ] **Bitplane coding** — for floating-point or integer arrays; strip the sign/exponent/mantissa planes separately, compress each with RLE; good for neural network weights
- [ ] **Zstd-lite** — LZ + entropy (Huffman or ANS) combined; much higher ratio than LZ4-LITE alone
