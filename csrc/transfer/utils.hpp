#include <cstdlib>
#include <string>
#include <vector>
#include <sstream>
#include <cuda_runtime.h>
std::vector<int> get_cuda_visible_devices() {
    std::vector<int> gpu_ids;
    
    if (const char* env = std::getenv("CUDA_VISIBLE_DEVICES")) {
        std::string cuda_visible_devices(env);
        std::istringstream iss(cuda_visible_devices);
        std::string part;
        
        while (std::getline(iss, part, ',')) {
            size_t dash_pos = part.find('-');
            if (dash_pos != std::string::npos) {
                int start = std::stoi(part.substr(0, dash_pos));
                int end = std::stoi(part.substr(dash_pos + 1));
                for (int i = start; i <= end; ++i) {
                    gpu_ids.push_back(i);
                }
            } else {
                gpu_ids.push_back(std::stoi(part));
            }
        }
    } else {
        int count;
        cudaGetDeviceCount(&count);
        for (int i = 0; i < count; ++i) {
            gpu_ids.push_back(i);
        }
    }
    
    return gpu_ids;
}

int logical_to_physical_device(int logical_id) {
    std::vector<int> vdevs = get_cuda_visible_devices();
    if (logical_id < 0 || logical_id >= static_cast<int>(vdevs.size())) {
        return -1;
    }
    return vdevs[logical_id];
}

int physical_to_logical_device(int physical_id) {
    if (physical_id < 0) {
        return -1;
    }
    
    std::vector<int> vdevs = get_cuda_visible_devices();
    for (size_t i = 0; i < vdevs.size(); ++i) {
        if (vdevs[i] == physical_id) {
            return static_cast<int>(i);
        }
    }
    return -1;
}