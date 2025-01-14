#include "util.h"

std::string device_to_string(Device device) {
    switch (device) {
        case Device::GPU:
            return "GPU";
        case Device::CPU:
            return "CPU";
        default:
            return "UNKNOWN";
    }
}

std::string alloc_status_to_string(AllocStatus status) {
    switch (status) {
        case AllocStatus::OK:
            return "OK";
        case AllocStatus::LATER:
            return "LATER";
        case AllocStatus::NEVER:
            return "NEVER";
        default:
            return "UNKNOWN";
    }
}

std::string sequence_stage_to_string(SequenceStage stage) {
    switch (stage) {
        case SequenceStage::PREFILL:
            return "PREFILL";
        case SequenceStage::DECODE:
            return "DECODE";
        default:
            return "UNKNOWN";
    }
}

std::string early_stopping_type_to_string(EarlyStoppingType type) {
    switch (type) {
        case EarlyStoppingType::TRUE:
            return "True";
        case EarlyStoppingType::FALSE:
            return "False";
        case EarlyStoppingType::NEVER:
            return "Never";
        default:
            return "UNKNOWN";
    }
}

std::string sequence_status_to_string(SequenceStatus status) {
    switch (status) {
        case SequenceStatus::WAITING:
            return "WAITING";
        case SequenceStatus::RUNNING:
            return "RUNNING";
        case SequenceStatus::SWAPPED:
            return "SWAPPED";
        case SequenceStatus::FINISHED_STOPPED:
            return "FINISHED_STOPPED";
        case SequenceStatus::FINISHED_LENGTH_CAPPED:
            return "FINISHED_LENGTH_CAPPED";
        case SequenceStatus::FINISHED_ABORTED:
            return "FINISHED_ABORTED";
        case SequenceStatus::FINISHED_IGNORED:
            return "FINISHED_IGNORED";
        default:
            return "UNKNOWN";
    }
}