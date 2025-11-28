//
// Created by Mengkang Li on 2025/10/27.
//
// Parallel Binary Search for Data Array on CPU
//

#include <iostream>
#include <vector>
#include "../utils.hpp"

// Binary Search - finds the FIRST occurrence of targets from [i, i + BATCH_SIZE - 1] in range [0, size - 1]
#pragma acc routine seq
void binarySearch(const int* vec, int size, int bits, const int* targets, int search_size, int i, int* results) {
    // Process a batch of searches to improve cache locality
    const int BATCH_SIZE = 4;  // Process 4 targets at a time
    
    for (int j = 0; j < BATCH_SIZE && (i + j) < search_size; j++) {
        register int target = targets[i + j];
        register int left = 0;
        register int right = size - 1;
        register int result = -1;
        
        // Branchless binary search to find first occurrence
        while (left <= right) {
            register int mid = left + ((right - left) >> 1);
            register int mid_val = vec[mid];
            
            // Use arithmetic instead of branches to avoid divergence
            register int cmp_less = (mid_val < target);
            register int cmp_equal = (mid_val == target);
            register int cmp_greater = (mid_val > target);
            
            // Update result if found
            result = cmp_equal * mid + (1 - cmp_equal) * result;
            
            // Update bounds using conditional moves (avoid branches)
            left = cmp_less * (mid + 1) + (1 - cmp_less) * left;
            
            // If found or greater, move right boundary left
            // right = (cmp_greater || cmp_equal) ? (mid - 1) : right;
            register int move_right = cmp_greater || cmp_equal;
            right = move_right * (mid - 1) + (1 - move_right) * right;
        }
        
        results[i + j] = result;
    }
}

std::vector<int> binarySearchArray(const std::vector<int>& vec, 
                                    const std::vector<int>& search_targets) {
    int n = vec.size();
    int nbits = 31 - __builtin_clz(n);
    int search_size = search_targets.size();
    std::vector<int> results(search_size, -1);
    
    const int* vec_ptr = vec.data();
    const int* targets_ptr = search_targets.data();
    int* results_ptr = results.data();
    
    // Use OpenACC to parallelize binary searches on GPU
    #pragma acc data copyin(vec_ptr[0:n], targets_ptr[0:search_size]) copyout(results_ptr[0:search_size])
    {
        // Process each search in parallel
        // Each thread handles one search to maximize parallelism
        #pragma acc parallel loop gang vector
        for (int i = 0; i < search_size; i++) {
            register int target = targets_ptr[i];
            register int left = 0;
            register int right = n - 1;
            register int result = -1;
            
            // Branchless binary search to find first occurrence
            while (left <= right) {
                register int mid = left + ((right - left) >> 1);
                register int mid_val = vec_ptr[mid];
                
                // Use arithmetic instead of branches to avoid divergence
                register int cmp_less = (mid_val < target);
                register int cmp_equal = (mid_val == target);
                register int cmp_greater = (mid_val > target);
                
                // Update result if found
                result = cmp_equal * mid + (1 - cmp_equal) * result;
                
                // Update bounds using conditional moves (avoid branches)
                left = cmp_less * (mid + 1) + (1 - cmp_less) * left;
                
                // If found or greater, move right boundary left
                register int move_right = cmp_greater || cmp_equal;
                right = move_right * (mid - 1) + (1 - move_right) * right;
            }
            
            results_ptr[i] = result;
        }
    }
    
    return results;
}

int main(int argc, char** argv) {
    // Verify input argument format
    if (argc != 2) {
        throw std::invalid_argument(
            "Invalid argument, should be: ./executable vector_size\n"
            );
    }
    const int size = atoi(argv[1]);
    
    std::vector<int> vec = createUniformVec(size);
    std::sort(vec.begin(), vec.end());
    
    const int search_size = size / 10;
    std::vector<int> search_targets(search_size);
    
    std::mt19937 gen(CSC4005_SEED);
    std::uniform_int_distribution<> dis(0, size - 1);
    
    for (int i = 0; i < search_size; i++) {
        int idx = dis(gen);
        search_targets[i] = vec[idx];
    }
    std::sort(search_targets.begin(), search_targets.end());
    
    auto start_time = std::chrono::high_resolution_clock::now();
    
    std::vector<int> results = binarySearchArray(vec, search_targets);
    
    auto end_time = std::chrono::high_resolution_clock::now();
    auto elapsed_time = std::chrono::duration_cast<std::chrono::milliseconds>(
        end_time - start_time);
    
    std::cout << "Parallel Array Binary Search Complete!" << std::endl;
    std::cout << "Execution Time: " << elapsed_time.count() << " milliseconds"
              << std::endl;
    
    checkSearchResult(vec, search_targets, results);
    
    return 0;
}

