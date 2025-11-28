//
// Created by Mengkang Li on 2025/10/27.
//
// Modified by Liu Yuxuan on 2024/10/28
// Email: yuxuanliu1@link.cuhk.edu.cn
//
// Task #4: Parallel Binary Search for Data Array on CPU
//

#include <iostream>
#include <vector>
#include <omp.h>
#include "../utils.hpp"

/**
 * TODO: Implement parallel binary search for multiple targets using OpenMP
 */
// Binary search that finds the first occurrence (like std::lower_bound)
int binarySearch(const std::vector<int>& vec, int target, int hint = 0) {
    int n = vec.size();
    if (n == 0) return -1;
    
    int left = 0;
    int right = n - 1;
    
    // Use exponential search from hint if provided and valid
    if (hint >= 0 && hint < n) {
        if (vec[hint] == target) {
            // Found at hint, but need to find first occurrence
            right = hint;
        } else if (vec[hint] < target) {
            // Expand right from hint
            left = hint;
            int step = 1;
            while (left + step < n && vec[left + step] < target) {
                step *= 2;
            }
            right = std::min(n - 1, left + step);
        } else {
            // Expand left from hint
            right = hint;
            int step = 1;
            while (right - step >= 0 && vec[right - step] > target) {
                step *= 2;
            }
            left = std::max(0, right - step);
        }
    }
    
    // Standard binary search to find first occurrence
    int result = -1;
    while (left <= right) {
        int mid = left + (right - left) / 2;
        if (vec[mid] == target) {
            result = mid;
            right = mid - 1;  // Continue searching left for first occurrence
        } else if (vec[mid] < target) {
            left = mid + 1;
        } else {
            right = mid - 1;
        }
    }
    
    return result;
}

std::vector<int> binarySearchArray(const std::vector<int>& vec, 
                                    const std::vector<int>& search_targets,
                                    int thread_num) {
    int search_size = search_targets.size();
    std::vector<int> results(search_size);
    
    omp_set_num_threads(thread_num);
    
    // Process searches in parallel
    // Since search_targets are sorted, we can use hints to improve performance
    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        int num_threads = omp_get_num_threads();
        int chunk_size = (search_size + num_threads - 1) / num_threads;
        int start = tid * chunk_size;
        int end = std::min(start + chunk_size, search_size);
        
        // Initialize hint based on the first target in this chunk
        int hint = 0;
        if (start > 0 && start < search_size) {
            // Estimate initial hint position based on target value
            int first_target = search_targets[start];
            hint = std::min(static_cast<int>(vec.size() - 1), 
                           static_cast<int>((static_cast<long long>(first_target) * vec.size()) / 
                                           (search_targets[search_size - 1] + 1)));
        }
        
        for (int i = start; i < end; i++) {
            int target = search_targets[i];
            results[i] = binarySearch(vec, target, hint);
            
            // Update hint for next search
            if (results[i] != -1) {
                hint = results[i];
            } else {
                // If not found, estimate position for next search
                // Since targets are sorted, next target will be >= current target
                if (i + 1 < end) {
                    // Keep hint at current position or slightly advance
                    hint = std::min(static_cast<int>(vec.size() - 1), hint);
                }
            }
        }
    }
    
    return results;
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
    
    // Create and sort the array
    std::vector<int> vec = createUniformVec(size);
    std::sort(vec.begin(), vec.end());
    
    // Generate search targets (10% of array size)
    const int search_size = size / 10;
    std::vector<int> search_targets(search_size);
    
    std::mt19937 gen(CSC4005_SEED);
    std::uniform_int_distribution<> dis(0, size - 1);
    
    // Randomly select search targets from the sorted array
    for (int i = 0; i < search_size; i++) {
        int idx = dis(gen);
        search_targets[i] = vec[idx];
    }
    // Sort search targets to exploit locality (optional optimization)
    std::sort(search_targets.begin(), search_targets.end());
    
    auto start_time = std::chrono::high_resolution_clock::now();
    
    std::vector<int> results = binarySearchArray(vec, search_targets, thread_num);
    
    auto end_time = std::chrono::high_resolution_clock::now();
    auto elapsed_time = std::chrono::duration_cast<std::chrono::milliseconds>(
        end_time - start_time);
    
    std::cout << "Parallel Array Binary Search Complete!" << std::endl;
    std::cout << "Execution Time: " << elapsed_time.count() << " milliseconds"
              << std::endl;
    
    checkSearchResult(vec, search_targets, results);
    
    return 0;
}

