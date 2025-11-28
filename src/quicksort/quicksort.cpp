//
// Created by Fang Zihao on 2025/10/31.
// Email: zihaofang1@link.cuhk.edu.cn
//
// Parallel Quick Sort
//

#include <iostream>
#include <vector>
#include <thread>
#include <omp.h> 
#include "../utils.hpp"

int partition(std::vector<int> &vec, int low, int high) {
    // Sequential partition using Lomuto partition scheme
    // Add bounds check
    if (low >= high || high < 0 || low >= vec.size() || high >= vec.size()) {
        return low;
    }
    
    int pivot = vec[high];
    int i = low - 1;

    for (int j = low; j < high; j++) {
        if (vec[j] <= pivot) {
            i++;
            std::swap(vec[i], vec[j]);
        }
    }

    std::swap(vec[i + 1], vec[high]);
    return i + 1;
}

void prefix_sum(std::vector<int> &vec, int low, int high) {
    // Sequential exclusive prefix sum (output[i] = sum of elements before i)
    int sum = 0;
    for (int i = low; i <= high; i++) {
        int temp = vec[i];
        vec[i] = sum;
        sum += temp;
    }
}

void prefix_sum_parallel(std::vector<int> &vec, int low, int high, int threads_num) {
    // Parallel exclusive prefix sum using OpenMP
    int size = high - low + 1;
    if (size <= 1) {
        if (size == 1) vec[low] = 0;
        return;
    }
    
    // Use sequential version for small arrays
    if (size < 1000) {
        prefix_sum(vec, low, high);
        return;
    }
    
    omp_set_num_threads(threads_num);
    
    // Simple parallel exclusive prefix sum: each thread computes its local exclusive prefix sum
    // Then add the sum of previous chunks
    int chunk_size = (size + threads_num - 1) / threads_num;
    std::vector<int> chunk_sums(threads_num, 0);
    
    #pragma omp parallel num_threads(threads_num)
    {
        int tid = omp_get_thread_num();
        int start = low + tid * chunk_size;
        int end = std::min(low + (tid + 1) * chunk_size - 1, high);
        
        if (start <= high) {
            int local_sum = 0;
            for (int i = start; i <= end; i++) {
                int temp = vec[i];
                vec[i] = local_sum;
                local_sum += temp;
            }
            chunk_sums[tid] = local_sum;
        }
    }
    
    // Compute exclusive prefix sum of chunk sums
    // chunk_sums[i] should be the sum of all previous chunks (exclusive)
    std::vector<int> chunk_prefix(threads_num, 0);
    for (int i = 1; i < threads_num; i++) {
        chunk_prefix[i] = chunk_prefix[i - 1] + chunk_sums[i - 1];
    }
    
    // Add chunk prefix sums to each element
    #pragma omp parallel num_threads(threads_num)
    {
        int tid = omp_get_thread_num();
        if (tid > 0) {
            int start = low + tid * chunk_size;
            int end = std::min(low + (tid + 1) * chunk_size - 1, high);
            int offset = chunk_prefix[tid];
            
            for (int i = start; i <= end; i++) {
                vec[i] += offset;
            }
        }
    }
}

int partition_parallel(std::vector<int> &vec, std::vector<int> &results, std::vector<int> &S, std::vector<int> &L, int low, int high, int threads_num) {
    if (low >= high) return low;
    
    int size = high - low + 1;
    int pivot = vec[high];
    
    // Use sequential partition for small arrays
    if (size < 1000) {
        return partition(vec, low, high);
    }
    
    omp_set_num_threads(threads_num);
    
    // Mark elements as smaller (S) or larger (L) than pivot
    #pragma omp parallel for
    for (int i = low; i <= high; i++) {
        int idx = i - low;
        if (vec[i] <= pivot) {
            S[idx] = 1;
            L[idx] = 0;
        } else {
            S[idx] = 0;
            L[idx] = 1;
        }
    }
    
    // Compute exclusive prefix sums for S and L
    prefix_sum(S, 0, size - 1);
    prefix_sum(L, 0, size - 1);
    
    // Count total elements smaller than or equal to pivot
    // After exclusive prefix sum, S[i] = count of elements <= pivot before position i
    // So count_small = S[size-1] + (if last element <= pivot)
    int count_small = 0;
    if (size > 0) {
        // Count manually to be safe
        for (int i = 0; i < size; i++) {
            if (vec[low + i] <= pivot) {
                count_small++;
            }
        }
    }
    
    // Scatter elements to their correct positions
    // Since we use exclusive prefix sum, each element should have a unique position
    // But we need to handle the case where multiple elements have the same prefix sum
    // Use a simpler approach: sequential scatter to avoid conflicts
    std::vector<int> offset_small(count_small, 0);
    std::vector<int> offset_large(size - count_small, 0);
    
    for (int i = low; i <= high; i++) {
        int idx = i - low;
        int pos;
        if (vec[i] <= pivot) {
            // Use S[idx] as base position, then add offset for duplicates
            int base_pos = S[idx];
            pos = base_pos + offset_small[base_pos];
            offset_small[base_pos]++;
            if (pos < count_small && low + pos < results.size()) {
                results[low + pos] = vec[i];
            }
        } else {
            // For larger elements
            int base_pos = L[idx];
            pos = count_small + base_pos + offset_large[base_pos];
            offset_large[base_pos]++;
            if (pos < size && low + pos < results.size()) {
                results[low + pos] = vec[i];
            }
        }
    }
    
    // Copy results back to vec
    #pragma omp parallel for
    for (int i = low; i <= high; i++) {
        if (i < results.size()) {
            vec[i] = results[i];
        }
    }
    
    return low + count_small - 1;
}

void quickSort(std::vector<int> &vec, std::vector<int> &results, std::vector<int> &S, std::vector<int> &L, int low, int high, int threads, int threads_limit) {
    // Add bounds check
    if (low < 0 || high < 0 || low >= vec.size() || high >= vec.size() || low > high) {
        return;
    }
    if (low == high) {
        return;  // Single element, already sorted
    }
    
    int size = high - low + 1;
    
    // For now, use sequential partition for correctness
    // Parallel partition can be enabled later after debugging
    int pivotIndex = partition(vec, low, high);
    
    // Ensure pivotIndex is valid
    if (pivotIndex < low || pivotIndex > high) {
        return;
    }
    
    // Recursively sort the two partitions
    // Control thread creation based on current thread count
    if (threads < threads_limit && size > 1000) {
        #pragma omp task shared(vec, results, S, L)
        {
            if (low < pivotIndex) {
                quickSort(vec, results, S, L, low, pivotIndex - 1, threads * 2, threads_limit);
            }
        }
        
        #pragma omp task shared(vec, results, S, L)
        {
            if (pivotIndex < high) {
                quickSort(vec, results, S, L, pivotIndex + 1, high, threads * 2, threads_limit);
            }
        }
        
        #pragma omp taskwait
    } else {
        // Sequential recursion
        if (low < pivotIndex) {
            quickSort(vec, results, S, L, low, pivotIndex - 1, threads, threads_limit);
        }
        if (pivotIndex < high) {
            quickSort(vec, results, S, L, pivotIndex + 1, high, threads, threads_limit);
        }
    }
}

int main(int argc, char** argv) {
    // Verify input argument format
    if (argc != 3) {
        throw std::invalid_argument(
            "Invalid argument, should be: ./executable threads_num vector_size\n"
            );
    }
    const int thread_num = atoi(argv[1]);
    const int size = atoi(argv[2]);
    std::vector<int> vec = createUniformVec(size); // use default seed
    std::vector<int> vec_clone = vec;

    std::vector<int> S(size);
    std::vector<int> L(size);
    std::vector<int> results(size);

    omp_set_num_threads(thread_num);
    
    auto start_time = std::chrono::high_resolution_clock::now();

    #pragma omp parallel
    {
        #pragma omp single
        {
            quickSort(vec, results, S, L, 0, size - 1, 1, thread_num);
        }
    }

    auto end_time = std::chrono::high_resolution_clock::now();
    auto elapsed_time = std::chrono::duration_cast<std::chrono::milliseconds>(
        end_time - start_time);
    
    std::cout << "Quick Sort Complete!" << std::endl;
    std::cout << "Execution Time: " << elapsed_time.count() << " milliseconds"
              << std::endl;

    checkSortResult(vec_clone, vec);

    return 0;
}