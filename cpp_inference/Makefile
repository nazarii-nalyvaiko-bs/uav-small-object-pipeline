CXX := clang++
ORT_PREFIX ?= /opt/homebrew/opt/onnxruntime
CXXFLAGS := -O3 -std=c++17 -Wall -Wextra -I$(ORT_PREFIX)/include/onnxruntime
LDFLAGS := -L$(ORT_PREFIX)/lib -lonnxruntime -Wl,-rpath,$(ORT_PREFIX)/lib

TARGET := uav_infer

all: $(TARGET)

$(TARGET): uav_infer.cpp
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

clean:
	rm -f $(TARGET)

.PHONY: all clean
