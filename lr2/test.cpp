#include <iostream>
#include <fstream>
#include <chrono>
#include <vector>
#include <omp.h>
#include <cmath>

float asm_factorial(unsigned int n){
    if (n > 12) return std::numeric_limits<float>::infinity();
    unsigned int result = 1;
    unsigned int counter = n;
    
    asm volatile (
        "mov %1, %%ecx\n\t"
        "mov %2, %%eax\n\t"
        "1:\n\t"
        "mul %%ecx\n\t"
        "loop 1b\n\t"
        "mov %%eax, %0\n\t"
        : "=m"(result)
        : "m"(counter), "m"(result)
        : "%eax", "%ecx", "cc"
    );
    return result;
}

float asm_add(float a, float b){
    float result;
    asm volatile (
        "flds %1\n\t"
        "fadds %2\n\t"
        "fstps %0\n\t"
        : "=m"(result)
        : "m"(a), "m"(b)
    );
    return result;
}

int main(){
    float a, b, h, epsilon;
    std::cout << "Enter a, b, h, epsilon: ";
    std::cin >> a >> b >> h >> epsilon;
    
    int num_points = (int)((b - a) / h) + 1;
    int num_cores = omp_get_max_threads();
    
    std::cout << "Using " << num_cores << " cores\n";
    std::cout << "Processing " << num_points << " points\n";
    
    std::ofstream csv("core_load_data.csv");
    csv << "Core,Iteration,Time" << std::endl;
    
    std::cout << "\nProcessing...\n";
    
    #pragma omp parallel
    {
        int core_id = omp_get_thread_num();
        
        #pragma omp for schedule(dynamic)
        for(int i = 0; i < num_points; i++) {
            float x = a + i * h;
            float y_x = (x*x*0.25 + x*0.5 + 1) * exp(0.5*x);
            float s_x = 1.0;
            
            auto start = std::chrono::high_resolution_clock::now();
            
            for(int k = 1; k < 10000; k++) {
                float fact = asm_factorial(k);
                if(fact == std::numeric_limits<float>::infinity()) break;
                
                float term = ((k*k + 1) / fact) * powf(x*0.5, (float)k);
                s_x = asm_add(s_x, term);
                
                if(k % 5 == 0) {
                    auto end = std::chrono::high_resolution_clock::now();
                    std::chrono::duration<double, std::milli> elapsed = end - start;
                    
                    #pragma omp critical
                    {
                        csv << core_id << "," << k << "," << elapsed.count() << std::endl;
                    }
                }
                
               // if(fabs(s_x - y_x) < epsilon) {
               //     break;
               // }
            }
        }
    }
    
    csv.close();
    
    std::cout << "\nDone! Data saved to core_load_data.csv\n";
    std::cout << "File contains: Core, Iteration, Time (milliseconds)\n";
    
    return 0;
}
