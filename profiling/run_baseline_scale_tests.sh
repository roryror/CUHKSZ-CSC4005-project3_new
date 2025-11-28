#!/bin/bash
# 使用与 baseline 相同的数据规模进行测试 (100M/200M)

BUILD_DIR="../build"
RESULTS_DIR="baseline_scale_results"
PERF_DIR="baseline_scale_perf"

mkdir -p $RESULTS_DIR
mkdir -p $PERF_DIR

echo "=========================================="
echo "Baseline Scale Performance Testing"
echo "Data Size: 100M (sorting), 200M (searching)"
echo "=========================================="
echo ""

# Test sizes matching baseline exactly
SORT_SIZE=100000000      # 100M
SEARCH_SIZE=200000000    # 200M

THREADS=(1 4 8 16 32)

# Function to run test with perf
run_test_with_perf() {
    local name=$1
    local cmd=$2
    local output_file=$3
    local perf_file=$4
    
    echo "Testing: $name"
    echo "Command: $cmd"
    
    perf stat -e cache-misses,page-faults,cycles,instructions,cache-references,branch-misses \
        -o "$perf_file" \
        $cmd > "$output_file" 2>&1
    
    echo "Results: $output_file"
    echo "Perf: $perf_file"
    echo ""
}

# Task 1: Parallel Merge Sort
echo "=== Task 1: Parallel Merge Sort (100M) ==="
for threads in "${THREADS[@]}"; do
    run_test_with_perf \
        "Merge Sort ($threads threads)" \
        "$BUILD_DIR/src/mergesort/mergesort $threads $SORT_SIZE" \
        "$RESULTS_DIR/mergesort_${threads}threads.txt" \
        "$PERF_DIR/mergesort_${threads}threads_perf.txt"
done

# Task 2: Parallel Quick Sort
echo "=== Task 2: Parallel Quick Sort (100M) ==="
for threads in "${THREADS[@]}"; do
    run_test_with_perf \
        "Quick Sort ($threads threads)" \
        "$BUILD_DIR/src/quicksort/quicksort $threads $SORT_SIZE" \
        "$RESULTS_DIR/quicksort_${threads}threads.txt" \
        "$PERF_DIR/quicksort_${threads}threads_perf.txt"
done

# Task 3: GPU Radix Sort
echo "=== Task 3: GPU Radix Sort (100M) ==="
run_test_with_perf \
    "Radix Sort (GPU)" \
    "$BUILD_DIR/src/radixsort-gpu/radixsort $SORT_SIZE" \
    "$RESULTS_DIR/radixsort_gpu.txt" \
    "$PERF_DIR/radixsort_gpu_perf.txt"

# Task 4: CPU Parallel Binary Search
echo "=== Task 4: CPU Parallel Binary Search (200M) ==="
for threads in "${THREADS[@]}"; do
    run_test_with_perf \
        "CPU Binary Search ($threads threads)" \
        "$BUILD_DIR/src/searching-cpu/searching_array_parallel $threads $SEARCH_SIZE" \
        "$RESULTS_DIR/searching_cpu_${threads}threads.txt" \
        "$PERF_DIR/searching_cpu_${threads}threads_perf.txt"
done

# Task 5: GPU Parallel Binary Search
echo "=== Task 5: GPU Parallel Binary Search (200M) ==="
run_test_with_perf \
    "GPU Binary Search" \
    "$BUILD_DIR/src/searching-gpu/searching_array_gpu $SEARCH_SIZE" \
    "$RESULTS_DIR/searching_gpu.txt" \
    "$PERF_DIR/searching_gpu_perf.txt"

echo "=========================================="
echo "All baseline scale tests completed!"
echo "Results saved in: $RESULTS_DIR/"
echo "Perf data saved in: $PERF_DIR/"
echo "=========================================="

