#include <sched.h>
#include <unistd.h>
#include <iostream>
#include <cmath>
#include <fstream>
#include <chrono>
#include <iomanip>
#include <vector>
#include <limits>
float asm_factorial(unsigned int n){
//	if (n > 20) return std::numeric_limits<double>::infinity();
	unsigned int result = 1;
	asm volatile (
			"fact: \n\t"
			"xor %%edx, %%edx \n\t"
			"mul %%ecx\n\t"
			"loop fact\n\t"
			:"+a"(result)
			:"c"(n)
			:"st"
			);
//	std::cout <<'\n'<< result <<'\n';
//	unsigned int j = 1;
//	for(unsigned int i = 1; i<=n; i++){
//	j*=i;
//	}
//	result = j;
	return result;
}
float asm_exp(float x, int stepen){
	int  copy = stepen - 1;
	if(copy == 0) return 1.0;
	float res;
	int num = 0;
	asm volatile (
		"flds %2 \n\t"
		"flds %2 \n\t"//на st(1)
		"mov %3, %%ecx \n\t"
		"cycle: \n\t"
		"fmul %%ST(1), %%ST(0)\n\t"
		"add $1, %1\n\t"
		"loop cycle\n\t"
		"end: \n\t"
		"fstps %0\n\t"
		"finit\n\t"
		:"=m"(res), "+m"(num)	
		:"m"(x), "c"(copy) 
		: "st"
	);
//	std::cout << "11"<<res<< '\n';
	return res;
}
float asm_add(float a, float b){
	float result;
	asm volatile (
		"finit\n\t"	
                "flds %1\n\t"
                "fadds %2\n\t"
                "fstps %0\n\t"
                "finit\n\t"
                :"=m"(result)
                :"m"(a), "m"(b)
                :"st"
                        );

	return result;
}
int main(){
	cpu_set_t mask;
	CPU_ZERO(&mask);
	CPU_SET(4,&mask);
	sched_setaffinity(0,sizeof(mask),&mask);
	float a, b, h, epsilon;
	std::cout << "Enter a, b, h, epsilon:";
	std::cin >> a >> b >> h >> epsilon;
	float s_x, y_x, temp,ss;
//	std::cout << asm_add((float)(asm_factorial(1)),asm_exp(1.005,40)) <<'\n';
	std::ofstream csv("dataSMT.csv");
	csv << "Time,Iterations" << std::endl;
	std::cout << "\n" << std::setw(10) << "x" << std::setw(15) << "Y(x)" << std::setw(15) << "S(x)" << std::setw(10) << "n" << std::endl;
//	std::cout << computeS(2.5,4)<<'\n';
	for(float x = a;x <= b;x += h){
		y_x = (x*x*0.25 + x*0.5+1)*exp(0.5*x);
		s_x = 1.0;
		int n = 0;
		auto start = std::chrono::high_resolution_clock::now();
		for(int k=1;k<10000;k++){
			temp = ((k*k + 1)/(asm_factorial(k)))*(powf(x*0.5,(float)k));
//			std::cout << asm_factorial(k) << '\n';
			s_x = asm_add(s_x,temp);
//			std::cout << s_x;
			if(fabs(s_x - y_x) < epsilon && n == 0 && k > 0){
				n = k;
				ss =s_x;
			}

			if (k % 5 == 0) {
				auto end = std::chrono::high_resolution_clock::now();
				std::chrono::duration<double> elapsed = end - start;
				csv << elapsed.count() << "," << k << std::endl;
			}
		}
		std::cout << std::fixed << std::setprecision(4) << std::setw(10) << x<< std::setw(15) << y_x << std::setw(15) << ss << std::setw(10) << n << std::endl;
	}
	csv.close();
	return 0;
}
