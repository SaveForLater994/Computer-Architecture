#include <iostream>
#include <cmath>
#include <fstream>
#include <chrono>
#include <iomanip>
#include <vector>
#include <cuda_runtime.h>

//CUDA для параллельного вычисления всех x
__global__ void compute_series_kernel(float* x_values, float* y_values, float epsilon, 
                                       float* result_sx, int* result_n, 
                                       int num_points, int max_iterations) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < num_points) {
        float x = x_values[idx];
        float y_x = y_values[idx];
        float s_x = 1.0f;
        int n = 0;
        float ss = 0.0f;
        
        for (int k = 1; k < max_iterations; k++) {
            //факториал
            unsigned int fact = 1;
            for (unsigned int i = 1; i <= k; i++) {
                fact *= i;
            }
            
            //член ряда
            float term = ((k * k + 1.0f) / fact) * powf(x * 0.5f, (float)k);
            s_x = s_x + term;
            
            if (fabsf(s_x - y_x) < epsilon && n == 0 && k > 0) {
                n = k;
                ss = s_x;
            }
        }
        
        result_sx[idx] = ss;
        result_n[idx] = n;
    }
}

//Y(x) на CPU
float compute_yx(float x) {
    return (x * x * 0.25f + x * 0.5f + 1.0f) * expf(0.5f * x);
}

int main() {
    float a, b, h, epsilon;
    std::cout << "Enter a, b, h, epsilon: ";
    std::cin >> a >> b >> h >> epsilon;
    
    //колтчество точек
    int num_points = (int)((b - a) / h) + 1;
    const int max_iterations = 10000;
    
    //память для ряда
    std::vector<float> h_x(num_points);
    std::vector<float> h_y(num_points);
    std::vector<float> h_result_sx(num_points);
    std::vector<int> h_result_n(num_points);
    
    for (int i = 0; i < num_points; i++) {
        h_x[i] = a + i * h;
        h_y[i] = compute_yx(h_x[i]);
    }
    
    float *d_x, *d_y, *d_result_sx;
    int *d_result_n;
    
    cudaMalloc(&d_x, num_points * sizeof(float));
    cudaMalloc(&d_y, num_points * sizeof(float));
    cudaMalloc(&d_result_sx, num_points * sizeof(float));
    cudaMalloc(&d_result_n, num_points * sizeof(int));
    
    //данные на устройство
    cudaMemcpy(d_x, h_x.data(), num_points * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_y, h_y.data(), num_points * sizeof(float), cudaMemcpyHostToDevice);
    
    int threads_per_block = 256;
    int blocks = (num_points + threads_per_block - 1) / threads_per_block;
    
    auto total_start = std::chrono::high_resolution_clock::now();
    
    compute_series_kernel<<<blocks, threads_per_block>>>(d_x, d_y, epsilon, d_result_sx, d_result_n, num_points, max_iterations);
    
    cudaDeviceSynchronize();
    
    auto total_end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> total_elapsed = total_end - total_start;
    
    cudaMemcpy(h_result_sx.data(), d_result_sx, num_points * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_result_n.data(), d_result_n, num_points * sizeof(int), cudaMemcpyDeviceToHost);
    
    std::ofstream csv("dataSMT.csv");
    csv << "Iteration,Time_ms" << std::endl;
    
    //запись времени
    std::vector<std::vector<double>> timings(num_points);
    
    for (int point_idx = 0; point_idx < num_points; point_idx++) {
        timings[point_idx].reserve(max_iterations / 5);
        
        float x = h_x[point_idx];
        float y_x = h_y[point_idx];
        float s_x = 1.0f;
        
        auto start = std::chrono::high_resolution_clock::now();
        
        for (int k = 1; k < max_iterations; k++) {
            unsigned int fact = 1;
            for (unsigned int i = 1; i <= k; i++) {
                fact *= i;
            }
            
            float term = ((k * k + 1.0f) / fact) * powf(x * 0.5f, (float)k);
            s_x = s_x + term;
            
            if (k % 5 == 0) {
                auto end = std::chrono::high_resolution_clock::now();
                std::chrono::duration<double, std::milli> elapsed = end - start;
                csv << k << "," << elapsed.count() << std::endl;
            }
        }
    }
    
     std::cout << "\n" << std::setw(10) << "x" 
              << std::setw(15) << "Y(x)" 
              << std::setw(15) << "S(x)" 
              << std::setw(10) << "n" << std::endl;
    
    for (int i = 0; i < num_points; i++) {
        std::cout << std::fixed << std::setprecision(4) 
                  << std::setw(10) << h_x[i] 
                  << std::setw(15) << h_y[i] 
                  << std::setw(15) << h_result_sx[i] 
                  << std::setw(10) << h_result_n[i] << std::endl;
    }
    
    std::cout << "\nTotal GPU computation time: " << total_elapsed.count() << " seconds" << std::endl;
    
    cudaFree(d_x);
    cudaFree(d_y);
    cudaFree(d_result_sx);
    cudaFree(d_result_n);
    
    csv.close();
    
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        std::cerr << "CUDA Error: " << cudaGetErrorString(error) << std::endl;
        return 1;
    }
    
    return 0;
}
