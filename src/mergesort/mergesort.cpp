//
// Created by Yang Yufan on 2023/10/31.
// Email: yufanyang1@link.cuhk.edu.cn
//
// Parallel Merge Sort
//

#include <iostream>
#include <vector>
#include <omp.h>
#include <algorithm>
#include "../utils.hpp"

void insertionSort(std::vector<int>& vec, int low, int high) {
    for (int i = low+1; i <= high; ++i) {
        int key = vec[i], j = i - 1;
        while (j >= low && vec[j] > key) {
            vec[j + 1] = vec[j];
            j--;
        }
        vec[j + 1] = key;
    }
}

// Helper function to find the position where target should be inserted in sorted array
int binarySearch(const std::vector<int>& vec, int l, int r, int target) {
    int left = l, right = r;
    while (left <= right) {
        int mid = left + (right - left) / 2;
        if (vec[mid] <= target) {
            left = mid + 1;
        } else {
            right = mid - 1;
        }
    }
    return left;
}

void merge(std::vector<int>& vec, int l, int m, int r) {
    // Sequential merge for small arrays or when parallel overhead is not worth it
    int n1 = m - l + 1;
    int n2 = r - m;

    std::vector<int> L(n1);
    std::vector<int> R(n2);

    for (int i = 0; i < n1; i++) {
        L[i] = vec[l + i];
    }
    for (int i = 0; i < n2; i++) {
        R[i] = vec[m + 1 + i];
    }

    int i = 0, j = 0, k = l;
    while (i < n1 && j < n2) {
        if (L[i] <= R[j]) {
            vec[k] = L[i];
            i++;
        } else {
            vec[k] = R[j];
            j++;
        }
        k++;
    }

    while (i < n1) {
        vec[k] = L[i];
        i++;
        k++;
    }

    while (j < n2) {
        vec[k] = R[j];
        j++;
        k++;
    }
}

void parMerge(std::vector<int>& vec, std::vector<int>& vec2, int l1, int r1, int l2, int r2, int l3, int depth) {
    int n1 = r1 - l1 + 1;
    int n2 = r2 - l2 + 1;
    int total = n1 + n2;
    
    // Use sequential merge for small arrays or when depth is too high
    if (total < 1000 || depth > 3) {
        int idx = 0;
        int i = l1, j = l2;
        while (i <= r1 && j <= r2) {
            if (vec[i] <= vec[j]) {
                vec2[l3 + idx] = vec[i];
                i++;
            } else {
                vec2[l3 + idx] = vec[j];
                j++;
            }
            idx++;
        }
        while (i <= r1) {
            vec2[l3 + idx] = vec[i];
            i++;
            idx++;
        }
        while (j <= r2) {
            vec2[l3 + idx] = vec[j];
            j++;
            idx++;
        }
        return;
    }
    
    // Parallel merge: find the median point in the merged array
    // We want to split the merged array into two halves at position k = total / 2
    int k = total / 2;
    
    // Find split point in first array using binary search
    // We want to find i such that there are k elements before position i in first array
    // and position (k-i) in second array
    int left = std::max(0, k - n2);
    int right = std::min(n1, k);
    int split1 = left;
    
    // Binary search for the correct split point
    while (left < right) {
        int mid = left + (right - left + 1) / 2;
        int split2 = k - mid;
        
        if (split2 < 0) {
            right = mid - 1;
            continue;
        }
        if (split2 > n2) {
            left = mid;
            continue;
        }
        
        // Check if this is a valid split point
        // Elements before split1 in first array and before split2 in second array
        // should form the first k elements of merged array
        bool valid = true;
        if (mid > 0 && split2 < n2) {
            if (vec[l1 + mid - 1] > vec[l2 + split2]) {
                right = mid - 1;
                continue;
            }
        }
        if (mid < n1 && split2 > 0) {
            if (vec[l1 + mid] < vec[l2 + split2 - 1]) {
                left = mid;
                continue;
            }
        }
        
        split1 = mid;
        break;
    }
    
    // If we didn't find a valid split, use the boundary
    if (left >= right) {
        split1 = left;
    }
    int split2 = k - split1;
    
    // Ensure split2 is within bounds
    if (split2 < 0) split2 = 0;
    if (split2 > n2) {
        split2 = n2;
        split1 = k - split2;
    }
    
    // Recursively merge the two halves in parallel
    #pragma omp task shared(vec, vec2)
    {
        if (split1 > 0 || split2 > 0) {
            parMerge(vec, vec2, l1, l1 + split1 - 1, l2, l2 + split2 - 1, l3, depth + 1);
        }
    }
    
    #pragma omp task shared(vec, vec2)
    {
        if (split1 < n1 || split2 < n2) {
            parMerge(vec, vec2, l1 + split1, r1, l2 + split2, r2, l3 + k, depth + 1);
        }
    }
    
    #pragma omp taskwait
}

void parMergeSort(std::vector<int>& vec, std::vector<int>& temp, const int &l, const int &r, int depth) {
    if (l >= r) return;
    
    int size = r - l + 1;
    
    // Use insertion sort for small arrays
    if (size < 32) {
        insertionSort(vec, l, r);
        return;
    }
    
    int m = l + (r - l) / 2;
    
    // Control thread creation based on depth
    // Only create tasks if we haven't created too many threads
    if (depth < 10) {
        #pragma omp task shared(vec, temp)
        {
            parMergeSort(vec, temp, l, m, depth + 1);
        }
        
        #pragma omp task shared(vec, temp)
        {
            parMergeSort(vec, temp, m + 1, r, depth + 1);
        }
        
        #pragma omp taskwait
    } else {
        // Sequential recursion for deep levels
        parMergeSort(vec, temp, l, m, depth + 1);
        parMergeSort(vec, temp, m + 1, r, depth + 1);
    }
    
    // Parallel merge the sorted halves
    // Use parallel merge for large arrays
    if (size > 1000 && depth < 3) {
        parMerge(vec, temp, l, m, m + 1, r, l, 0);
        // Copy back from temp to vec in parallel
        #pragma omp parallel for
        for (int i = l; i <= r; i++) {
            vec[i] = temp[i];
        }
    } else {
        // Use sequential merge for small arrays
        merge(vec, l, m, r);
    }
}

void mergeSort(std::vector<int>& vec, int l, int r, int thread_num) {
    omp_set_num_threads(thread_num);
    std::vector<int> temp(vec.size());
    
    #pragma omp parallel
    {
        #pragma omp single
        {
            parMergeSort(vec, temp, l, r, 0);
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

    auto start_time = std::chrono::high_resolution_clock::now();

    mergeSort(vec, 0, size - 1, thread_num);

    auto end_time = std::chrono::high_resolution_clock::now();
    auto elapsed_time = std::chrono::duration_cast<std::chrono::milliseconds>(
        end_time - start_time);
    
    std::cout << "Merge Sort Complete!" << std::endl;
    std::cout << "Execution Time: " << elapsed_time.count() << " milliseconds"
              << std::endl;

    checkSortResult(vec_clone, vec);
}
