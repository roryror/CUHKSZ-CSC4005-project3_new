# Project 3: Parallel Sorting/Searching Algorithms Report

## 1. Compilation and Execution Instructions

### Compilation
```bash
cd /nfsmnt/122090154/project3_new
mkdir -p build
cd build
cmake ..
make
```

### Execution
```bash
# Task 1: Merge Sort
./src/mergesort/mergesort <threads> <vector_size>

# Task 2: Quick Sort
./src/quicksort/quicksort <threads> <vector_size>

# Task 3: GPU Radix Sort
./src/radixsort-gpu/radixsort <vector_size>

# Task 4: CPU Parallel Search
./src/searching-cpu/searching_array_parallel <threads> <vector_size>

# Task 5: GPU Parallel Search
./src/searching-gpu/searching_array_gpu <vector_size>
```

## 2. Algorithm Design and Implementation

### Task 1: Parallel Merge Sort (CPU)

**Design Approach:**
- Use OpenMP `task` directive for dynamic thread creation
- Recursively divide array and sort subarrays in parallel
- Implement parallel merge (`parMerge`): use binary search to find split point, recursively merge two subarrays in parallel
- Use insertion sort for small arrays

**Key Implementation:**
- `parMergeSort`: Control recursion depth (depth < 10) to avoid excessive thread creation
- `parMerge`: Use binary search to find merge point, recursively merge in parallel
- Small arrays (size < 32) use insertion sort

### Task 2: Parallel Quick Sort (CPU)

**Design Approach:**
- Use OpenMP `task` directive for parallel recursion
- Use Lomuto partition algorithm
- Control thread creation to avoid over-parallelization

**Key Implementation:**
- `quickSort`: Recursively divide, use `#pragma omp task` to process left and right partitions in parallel
- Control thread creation: `threads < threads_limit && size > 1000`
- Note: Parallel partition implementation has correctness issues, currently using sequential partition

### Task 3: GPU Radix Sort

**Design Approach:**
- Implement radix sort on GPU using OpenACC
- Process 8 bits at a time (base 256), 4 passes total
- Each pass: compute histogram → prefix sum → scatter elements

**Key Implementation:**
- Due to OpenACC atomic operation limitations, histogram and scatter are computed on CPU
- Use `#pragma acc update host/device` for data transfer
- Prefix sum and final copy executed in parallel on GPU

### Task 4: CPU Parallel Binary Search

**Design Approach:**
- Use `#pragma omp parallel for` to process multiple search targets in parallel
- Exploit sorted search targets using "hint" strategy
- Combine with exponential search to narrow search range

**Key Implementation:**
- Each thread processes a chunk of search targets
- Use hint (previous search result) as starting point for next search
- Use exponential search optimization for sorted search targets

### Task 5: GPU Parallel Binary Search

**Design Approach:**
- Use OpenACC to process multiple searches in parallel on GPU
- Use branchless binary search to avoid GPU branch divergence
- Use arithmetic operations instead of conditional branches

**Key Implementation:**
- `#pragma acc parallel loop gang vector` to parallelize searches
- Use `register` variables and arithmetic operations instead of `if-else`
- Each GPU thread processes one search target

## 3. Experimental Results and Numerical Analysis

### Experimental Setup
- Sorting data size: 100,000,000 (100M)
- Searching data size: 200,000,000 (200M)
- Search target count: 20,000,000 (10%)

### 3.1 Merge Sort Performance

| Threads | Execution Time(ms) | std::sort Time(ms) | vs std::sort | Baseline(ms) | Speedup (vs 1 thread) |
|---------|-------------------|-------------------|-------------|--------------|----------------------|
| 1       | 17000             | 10745             | 1.58x       | 18587        | 1.00x                |
| 4       | 7046              | 11245             | 0.63x       | 8295         | 2.41x                |
| 8       | 4544              | 10757             | 0.42x       | 5276         | 3.74x                |
| 16      | 2571              | 11025             | 0.23x       | 2940         | 6.61x                |
| 32      | 1827              | 10847             | 0.17x       | 1987         | 9.31x                |

**Analysis:**
- Performance better than baseline at all thread counts (8-15% faster)
- Achieved 9.31x speedup at 32 threads
- Faster than std::sort with 4+ threads

### 3.2 Quick Sort Performance

| Threads | Execution Time(ms) | std::sort Time(ms) | vs std::sort | Baseline(ms) | Speedup (vs 1 thread) |
|---------|-------------------|-------------------|-------------|--------------|----------------------|
| 1       | 12612             | 10920             | 1.16x       | 12394        | 1.00x                |
| 4       | 6718              | 10626             | 0.63x       | 6913         | 1.88x                |
| 8       | 4300              | 10793             | 0.40x       | 4008         | 2.93x                |
| 16      | 3112              | 11086             | 0.28x       | 2796         | 4.05x                |
| 32      | 3336              | 10760             | 0.31x       | 2259         | 3.78x                |

**Analysis:**
- Performance close to baseline at 1-8 threads
- Slightly slower than baseline at 16 threads (+11%)
- Significantly slower than baseline at 32 threads (+48%), likely due to excessive thread synchronization overhead

### 3.3 GPU Radix Sort Performance

| Implementation | Execution Time(ms) | std::sort Time(ms) | vs std::sort | Baseline(ms) |
|----------------|-------------------|-------------------|-------------|--------------|
| Ours           | 4636              | 10905             | 0.43x       | 618          |
| Baseline       | 618               | 10077             | 0.06x       | -            |

**Analysis:**
- Performance significantly slower than baseline (7.5x slower)
- Reason: Histogram and scatter computed on CPU, causing frequent CPU-GPU data transfers
- Each sorting pass requires 3 data transfers (host→device, device→host, host→device)

### 3.4 CPU Parallel Search Performance

| Threads | Execution Time(ms) | Baseline(ms) | Speedup (vs 1 thread) | Efficiency |
|---------|-------------------|--------------|----------------------|------------|
| 1       | 998               | 2117         | 1.00x                | 100%       |
| 4       | 315               | 645          | 3.17x                | 79%        |
| 8       | 203               | 357          | 4.92x                | 61%        |
| 16      | 161               | 212          | 6.20x                | 39%        |
| 32      | 122               | 150          | 8.18x                | 26%        |

**Analysis:**
- Performance better than baseline at all thread counts (19-53% faster)
- Achieved 8.18x speedup at 32 threads
- Efficiency decreases with more threads, but absolute performance still better than baseline

### 3.5 GPU Parallel Search Performance

| Implementation | Execution Time(ms) | Baseline(ms) |
|----------------|-------------------|--------------|
| Ours           | 355               | 352          |
| Baseline       | 352               | -            |

**Analysis:**
- Performance almost identical to baseline (+1%)
- Branchless implementation effectively avoids GPU branch divergence

## 4. Optimization Attempts

### 4.1 Merge Sort Optimizations
1. **Parallel Merge**: Implement `parMerge` using binary search to find split point, recursively merge in parallel
2. **Insertion Sort**: Use insertion sort for small arrays (<32) to reduce recursion overhead
3. **Depth Control**: Limit recursion depth (depth < 10) to avoid excessive thread creation
4. **Parallel Copy**: Use `#pragma omp parallel for` to copy merged results back to original array in parallel

### 4.2 Quick Sort Optimizations
1. **Parallel Recursion**: Use OpenMP tasks to process left and right partitions in parallel
2. **Thread Control**: Decide whether to create new tasks based on data size and current thread count
3. **Note**: Attempted to implement parallel partition but encountered correctness issues, currently using sequential partition

### 4.3 GPU Radix Sort Optimization Attempts
1. **Attempted GPU Atomic Operations**: Cannot use due to OpenACC compiler limitations
2. **CPU Computation + GPU Transfer**: Current implementation, but poor performance
3. **Optimization Direction**: Should implement complete parallel histogram and scatter on GPU

### 4.4 CPU Search Optimizations
1. **Hint Strategy**: Exploit sorted search targets, use previous search result as hint
2. **Exponential Search**: Use exponential search on sorted targets to narrow range
3. **Chunk Allocation**: Each thread processes consecutive chunks to improve cache locality

### 4.5 GPU Search Optimizations
1. **Branchless Search**: Use arithmetic operations instead of conditional branches to avoid GPU branch divergence
2. **Register Variables**: Use `register` keyword to hint compiler optimization

## 5. Interesting Findings

1. **Merge Sort Performs Excellently**: Faster than baseline at all thread counts, demonstrating effectiveness of parallel merge strategy
2. **Quick Sort Performance Degrades at 32 Threads**: Likely due to thread synchronization overhead exceeding parallel benefits
3. **GPU Radix Sort Poor Performance**: CPU-GPU data transfer overhead is main bottleneck, requiring 3 transfers per pass
4. **CPU Search Efficiency Decreases but Performance Still Superior**: Although efficiency decreases with more threads, absolute performance still better than baseline
5. **GPU Search Performance Matches Baseline**: Branchless implementation effectively avoids branch divergence issues

## 6. Perf Performance Analysis

### 6.1 Merge Sort (16 threads)

```
cache-misses:     280,484,842 (73.837% of cache refs)
page-faults:      1,035,264
cycles:           93,161,183,736
instructions:     88,804,710,033 (0.95 insn per cycle)
branch-misses:    2,413,524,281
```

**Analysis:**
- IPC (instructions per cycle) 0.95, indicating good instruction-level parallelism
- Cache miss rate 73.8%, high but acceptable
- Many branch prediction failures, but merge sort branch patterns are relatively predictable

### 6.2 Quick Sort (32 threads)

```
cache-misses:     182,828,995 (77.850% of all cache refs)
page-faults:      855,611
cycles:           82,368,837,348
instructions:     71,418,173,959 (0.87 insn per cycle)
branch-misses:    2,325,697,414
```

**Analysis:**
- IPC 0.87, slightly lower than merge sort
- Cache miss rate 77.9%, high, may affect performance
- Performance degradation at 32 threads may be related to cache contention and synchronization overhead

### 6.3 GPU Radix Sort

```
cache-misses:     215,941,213 (75.890% of all cache refs)
page-faults:      994,980
cycles:           49,056,022,233
instructions:     40,054,002,944 (0.82 insn per cycle)
```

**Analysis:**
- IPC 0.82, low, possibly due to CPU-GPU data transfer waiting
- Many page faults (994,980), indicating frequent memory allocation and transfer
- Main bottleneck is data transfer rather than computation

### 6.4 CPU Search (16 threads)

```
cache-misses:     239,331,902 (81.216% of all cache refs)
page-faults:      249,368
cycles:           91,339,718,664
instructions:     74,509,407,096 (0.82 insn per cycle)
branch-misses:    2,916,568,853
```

**Analysis:**
- Cache miss rate 81.2%, high, but search operations inherently have random memory access patterns
- Many branch prediction failures, but search performance still better than baseline

### 6.5 Performance Bottleneck Summary

1. **Cache Misses**: All tasks have cache miss rates of 70-80%, a major bottleneck
2. **Branch Prediction**: Quick sort and search have many branch prediction failures
3. **Data Transfer**: CPU-GPU data transfer in GPU radix sort is the biggest bottleneck
4. **Thread Synchronization**: Quick sort synchronization overhead at 32 threads is excessive

## 7. Analysis of Poor Performance Cases

### 7.1 Quick Sort Poor Performance at 32 Threads (+48%)

**Reasons:**
1. **Parallel Partition Not Enabled**: Currently using sequential partition, which becomes bottleneck at 32 threads
2. **Thread Synchronization Overhead**: `taskwait` synchronization overhead for many threads exceeds parallel benefits
3. **Cache Contention**: 32 threads accessing different parts of same array causes cache line contention
4. **Load Imbalance**: Quick sort partition sizes are uneven, causing load imbalance

### 7.2 GPU Radix Sort Poor Performance (7.5x slower)

**Reasons:**
1. **CPU Histogram Computation**: Each pass requires histogram computation on CPU, then transfer to GPU
2. **CPU Scatter Computation**: Each pass requires scatter operation on CPU, then transfer results to GPU
3. **Frequent Data Transfers**: Each sorting pass requires 3 CPU-GPU data transfers (host→device, device→host, host→device)
4. **OpenACC Limitations**: Due to OpenACC compiler limitations on atomic operations, cannot implement complete parallel histogram on GPU
5. **Data Transfer Overhead**: 100M data transfer takes hundreds of milliseconds each time, 4 passes require multiple transfers

**Improvement Directions:**
- Should implement complete parallel histogram computation on GPU (using shared memory and atomic operations)
- Should implement parallel scatter operation on GPU
- Reduce data transfer frequency, complete all computation on GPU when possible

## 8. Summary

This experiment successfully implemented 5 parallel sorting and searching algorithms:
- **Merge Sort**: Excellent performance, better than baseline at all thread counts
- **Quick Sort**: Good performance at 1-8 threads, performance degrades at 32 threads
- **GPU Radix Sort**: Poor performance due to data transfer overhead
- **CPU Search**: Excellent performance, better than baseline at all thread counts
- **GPU Search**: Performance matches baseline

Key Takeaways:
1. Parallel merge strategy significantly improves merge sort performance
2. Data transfer overhead is an important consideration in GPU programming
3. Branchless implementation is important for GPU performance
4. Synchronization overhead may exceed parallel benefits when using too many threads
