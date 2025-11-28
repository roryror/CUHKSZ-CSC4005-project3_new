//
// Created by Lyu You on 2024/10/16
// Email: 121090404@link.cuhk.edu.cn
//
// Sequential Radix Sort
//

#include <openacc.h>
#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <cstring>
#include "../utils.hpp"

#define BASE 256
#define BASE_BITS 8
#define NUM_GANGS 1024

void radixSort(std::vector<int> &vec) {
    int n = vec.size();
    if (n == 0) return;
    
    int *vec_raw = vec.data();
    std::vector<int> output(n);
    int *output_raw = output.data();
    
    // Allocate arrays for counting and prefix sums
    std::vector<int> count(BASE, 0);
    std::vector<int> start_pos(BASE, 0);
    std::vector<int> offset(BASE, 0);
    
    // Transfer data to GPU
    #pragma acc data copy(vec_raw[0:n]) create(output_raw[0:n], count[0:BASE], start_pos[0:BASE], offset[0:BASE])
    {
        // Process each digit (8 bits at a time, 4 passes for 32-bit integers)
        for (int shift = 0; shift < 32; shift += BASE_BITS) {
            // Step 1: Histogram - Count occurrences of each digit value on CPU
            // (OpenACC atomic operations on arrays have limitations)
            std::memset(count.data(), 0, sizeof(int) * BASE);
            #pragma acc update device(count[0:BASE])
            
            // Histogram will be computed on CPU below
            
            // Compute histogram on CPU (more reliable than GPU atomic)
            #pragma acc update host(vec_raw[0:n])
            std::memset(count.data(), 0, sizeof(int) * BASE);
            for (int i = 0; i < n; i++) {
                int digit = (vec_raw[i] >> shift) & (BASE - 1);
                count[digit]++;
            }
            #pragma acc update device(count[0:BASE])
            
            // Step 2: Prefix sum (scan) - Compute starting positions for each digit on CPU
            #pragma acc update host(count[0:BASE])
            start_pos[0] = 0;
            for (int d = 1; d < BASE; d++) {
                start_pos[d] = start_pos[d - 1] + count[d - 1];
            }
            #pragma acc update device(start_pos[0:BASE])
            
            // Step 3: Reset offset array and scatter on CPU
            // Use CPU for scatter to avoid GPU memory issues
            #pragma acc update host(vec_raw[0:n], start_pos[0:BASE])
            std::memset(offset.data(), 0, sizeof(int) * BASE);
            for (int i = 0; i < n; i++) {
                int digit = (vec_raw[i] >> shift) & (BASE - 1);
                int pos = start_pos[digit] + offset[digit];
                if (pos >= 0 && pos < n) {
                    output_raw[pos] = vec_raw[i];
                }
                offset[digit]++;
            }
            #pragma acc update device(output_raw[0:n])
            
            // Step 5: Copy output back to input
            #pragma acc parallel loop gang vector present(vec_raw[0:n], output_raw[0:n])
            for (int i = 0; i < n; i++) {
                vec_raw[i] = output_raw[i];
            }
        }
    }
}

int main(int argc, char** argv) {
    // Verify input argument format
    if (argc != 2) {
        throw std::invalid_argument(
            "Invalid argument, should be: ./executable vector_size\n"
            );
    }

    const int size = atoi(argv[1]);

    const int seed = 4005;

    std::vector<int> vec = createUniformVec(size, seed);
    std::vector<int> vec_clone = vec;
    auto start_time = std::chrono::high_resolution_clock::now();

    radixSort(vec);

    auto end_time = std::chrono::high_resolution_clock::now();
    auto elapsed_time = std::chrono::duration_cast<std::chrono::milliseconds>(
        end_time - start_time);
    
    std::cout << "Radix Sort Complete!" << std::endl;
    std::cout << "Execution Time: " << elapsed_time.count() << " milliseconds"
              << std::endl;
    
    checkSortResult(vec_clone, vec);
    return 0;
}