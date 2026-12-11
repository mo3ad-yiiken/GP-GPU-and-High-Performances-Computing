#include "attention/common.h"

namespace attn {

const char* to_string(Status s) {
    switch (s) {
        case Status::Ok: return "OK";
        case Status::NotImplemented: return "NOT_IMPLEMENTED";
        case Status::InvalidArgument: return "INVALID_ARGUMENT";
        case Status::Unsupported: return "UNSUPPORTED";
        case Status::OutOfMemory: return "OUT_OF_MEMORY";
        case Status::CudaError: return "CUDA_ERROR";
        case Status::NoDevice: return "NO_DEVICE";
        case Status::NotCompiled: return "NOT_COMPILED";
    }
    return "UNKNOWN";
}

static void set_why(std::string* why, const char* msg) {
    if (why) *why = msg;
}

bool AttentionDims::is_valid(std::string* why) const {
    if (seq_len <= 0) { set_why(why, "seq_len doit être > 0"); return false; }
    if (head_dim <= 0) { set_why(why, "head_dim doit être > 0"); return false; }
    if (heads != 1 || batch != 1) {
        set_why(why, "multi-head / batch non supportés pour l'instant (heads == batch == 1)");
        return false;
    }
    return true;
}

bool LaunchConfig::is_valid(std::string* why) const {
    if (tile != 8 && tile != 16 && tile != 32) { set_why(why, "tile doit valoir 8, 16 ou 32"); return false; }
    if (threads < 32 || threads > 1024 || (threads & (threads - 1)) != 0) {
        set_why(why, "threads doit être une puissance de 2 dans [32, 1024]");
        return false;
    }
    return true;
}

Status validate_args(const float* Q, const float* K, const float* V, const float* O,
                     const AttentionDims& dims, const LaunchConfig& cfg) {
    if (!Q || !K || !V || !O) return Status::InvalidArgument;
    if (!dims.is_valid()) return Status::InvalidArgument;
    if (!cfg.is_valid()) return Status::InvalidArgument;
    return Status::Ok;
}

}  // namespace attn
