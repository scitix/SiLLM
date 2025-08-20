CXX := g++
INCLUDES := -I/usr/local/cuda/include -I/usr/include/libnl3
LIBDIRS := -L/usr/local/cuda/lib64
LDLIBS := -lnccl -lcudart -libverbs
CXXFLAGS := -std=c++11 -O3 -fPIC -Wall -Wextra -Wshadow $(INCLUDES)
LDFLAGS := -shared $(LIBDIRS)
SRC := transfer.cpp
TARGET := transfer.so

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(SRC)
	$(CXX) $(CXXFLAGS) $(LDFLAGS) -o $@ $< $(LDLIBS)

clean:
	rm -f $(TARGET)
