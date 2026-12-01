all: basic patterns

%: %.cu
	nvcc -std=c++17 -O2 $< -o $@ -lcuda

clean:
	rm -f basic patterns
