#include <iostream>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <vector>
#include <cuda_runtime.h>

//CUDA
__global__ void compute_series_with_timing_kernel(
    float* x_values, float* y_values, float epsilon,
    float* result_sx, int* result_n,
    int* iteration_times, float* gpu_timestamps,
    int num_points, int max_iterations, int time_interval) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < num_points) {
        float x = x_values[idx];
        float y_x = y_values[idx];
        float s_x = 1.0f;
        int n = 0;
        float ss = 0.0f;
        bool found = false;
        
        //время в миллисекундах
        unsigned long long start_time = clock64();
        
        for (int k = 1; k < max_iterations; k++) {
            //Факториал
            unsigned int fact = 1;
            for (unsigned int i = 1; i <= k; i++) {
                fact *= i;
            }
            
            //Член ряда
            float term = ((k * k + 1.0f) / fact) * powf(x * 0.5f, (float)k);
            s_x = s_x + term;
            
            //Проверка сходимости
            if (fabsf(s_x - y_x) < epsilon && !found && k > 0) {
                n = k;
                ss = s_x;
                found = true;
            }
            
           
            if (k % time_interval == 0) {
                int time_idx = idx * (max_iterations / time_interval) + (k / time_interval) - 1;
                if (time_idx < num_points * (max_iterations / time_interval)) {
                    iteration_times[time_idx] = k;
                    unsigned long long current_time = clock64();
                    //Конвертируем такты в миллисекундs(для GPU с частотой ~1 GHz)
                    gpu_timestamps[time_idx] = (float)(current_time - start_time) / 1000000.0f;
                }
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
    
    //Количество точек
    int num_points = (int)((b - a) / h) + 1;
    const int max_iterations = 10000;
    const int time_interval = 5; // Записывать время каждые 5 итераций
    const int num_time_points = num_points * (max_iterations / time_interval);
    
    //Память для данных
    std::vector<float> h_x(num_points);
    std::vector<float> h_y(num_points);
    std::vector<float> h_result_sx(num_points);
    std::vector<int> h_result_n(num_points);
    std::vector<int> h_iteration_times(num_time_points, 0);
    std::vector<float> h_gpu_timestamps(num_time_points, 0.0f);
    
    //Заполнение x и y
    for (int i = 0; i < num_points; i++) {
        h_x[i] = a + i * h;
        h_y[i] = compute_yx(h_x[i]);
    }
    
    //Выделение памяти на GPU
    float *d_x, *d_y, *d_result_sx, *d_gpu_timestamps;
    int *d_result_n, *d_iteration_times;
    
    cudaMalloc(&d_x, num_points * sizeof(float));
    cudaMalloc(&d_y, num_points * sizeof(float));
    cudaMalloc(&d_result_sx, num_points * sizeof(float));
    cudaMalloc(&d_result_n, num_points * sizeof(int));
    cudaMalloc(&d_iteration_times, num_time_points * sizeof(int));
    cudaMalloc(&d_gpu_timestamps, num_time_points * sizeof(float));
    
    //Копирование данных на GPU
    cudaMemcpy(d_x, h_x.data(), num_points * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_y, h_y.data(), num_points * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(d_iteration_times, 0, num_time_points * sizeof(int));
    cudaMemset(d_gpu_timestamps, 0, num_time_points * sizeof(float));
    
    //блоки и потоки
    int threads_per_block = 256;
    int blocks = (num_points + threads_per_block - 1) / threads_per_block;
    
    std::cout << "Starting GPU computation..." << std::endl;
    std::cout << "Number of points: " << num_points << std::endl;
    std::cout << "Blocks: " << blocks << ", Threads per block: " << threads_per_block << std::endl;
    
    //Измерение общего времени GPU
    cudaEvent_t start_event, stop_event;
    cudaEventCreate(&start_event);
    cudaEventCreate(&stop_event);
    
    cudaEventRecord(start_event);
    
    //Запуск ядра
    compute_series_with_timing_kernel<<<blocks, threads_per_block>>>(
        d_x, d_y, epsilon, d_result_sx, d_result_n,
        d_iteration_times, d_gpu_timestamps, 
        num_points, max_iterations, time_interval
    );
    
    cudaEventRecord(stop_event);
    cudaDeviceSynchronize();
    
    //Проверка ошибок после запуска ядра
    cudaError_t kernel_error = cudaGetLastError();
    if (kernel_error != cudaSuccess) {
        std::cerr << "Kernel launch error: " << cudaGetErrorString(kernel_error) << std::endl;
        return 1;
    }
    
    float gpu_time_ms = 0;
    cudaEventElapsedTime(&gpu_time_ms, start_event, stop_event);
    
    std::cout << "GPU kernel execution time: " << gpu_time_ms << " ms" << std::endl;
    
    //Копирование результатов обратно
    cudaMemcpy(h_result_sx.data(), d_result_sx, num_points * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_result_n.data(), d_result_n, num_points * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_iteration_times.data(), d_iteration_times, num_time_points * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_gpu_timestamps.data(), d_gpu_timestamps, num_time_points * sizeof(float), cudaMemcpyDeviceToHost);
    
    //запись в файл
    std::ofstream csv("dataGPU.csv");
    csv << "Iteration,Time_ms" << std::endl;
    int csv_count = 0;
    for (int point_idx = 0; point_idx < num_points; point_idx++) {
        for (int t = 0; t < max_iterations / time_interval; t++) {
            int idx = point_idx * (max_iterations / time_interval) + t;
            int iteration = h_iteration_times[idx];
            float timestamp = h_gpu_timestamps[idx];
            
            if (iteration > 0) { 
    		    csv << iteration << "," << timestamp << std::endl;
                csv_count++;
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
    
    std::cout << "\nTotal GPU computation time: " << gpu_time_ms << " ms" << std::endl;
    std::cout << "CSV entries written: " << csv_count << std::endl;
    
    //очистка для gpu
    cudaFree(d_x);
    cudaFree(d_y);
    cudaFree(d_result_sx);
    cudaFree(d_result_n);
    cudaFree(d_iteration_times);
    cudaFree(d_gpu_timestamps);
    
    cudaEventDestroy(start_event);
    cudaEventDestroy(stop_event);
    
    csv.close();
    
    return 0;
}
