#pragma once
// Centralized runtime environment-variable configuration for torch_converse2d.
// Plain standard C++ header (no ATen or CUDA dependencies) so both host .cpp
// and cuFFTDx .cu translation units share one zero-allocation parser.
//
// Caching semantics (preserved identically to baseline 6687e23):
//   - Cached on first use: CONVERSE2D_INFERENCE_PATH (in runtime.cpp),
//     CONVERSE2D_TRAINING_PATH (in runtime.cpp), CONVERSE2D_PDL (here).
//   - Dynamic per call: all other switches (required by runtime env toggling
//     and unit tests).
//
// Isolated subsystems kept outside this header (untouched by simplification):
//   - CONVERSE2D_CUBLASLT        (peripheral/pointwise_lt.cpp)
//   - CONVERSE2D_FFT_CALLBACKS   (training/legacy_full/fft_callbacks.cpp)
//   - CONVERSE2D_PRODUCT_PATTERN (training/legacy_full/full_kernels.cu)
#include <cstdint>

namespace converse2d::config {

enum class TmaPipe2Mode : int {
    Off = 0,
    Auto = 1,
    Force = 2,
};

enum class RowCufftdxMode : int {
    Off = 0,
    Auto = 1,
    Portable = 2,
    Force = 3,
};

enum class PolyphaseMode : int {
    Auto = 0,
    Off = 1,
    Form1 = 2,
    Form1Hot = 3,
    Form2b = 4,
};

enum class PolyphaseTrainMode : int64_t {
    Auto = 0,
    Off = 1,
    Force = 2,
    ForceForm1 = 3,
    ForceForm2b = 4,
};

// Raw strings forwarded to runtime.cpp (cached & validated there on first use).
const char *inference_path_env(); // CONVERSE2D_INFERENCE_PATH
const char *training_path_env();  // CONVERSE2D_TRAINING_PATH

// Dynamic runtime controls.
bool amp_mode_mixed_io();              // CONVERSE2D_AMP_MODE (io|branch|full)
int scaled_spectrum_mode_raw();        // CONVERSE2D_SCALED_SPECTRUM (0=Off, 1=Auto, 2=Force)
bool tma_enabled();                    // CONVERSE2D_TMA (default on; "0" disables)
bool pdl_enabled();                    // CONVERSE2D_PDL (default on; "0" disables; cached on first use)
TmaPipe2Mode tma_pipe2_mode();         // CONVERSE2D_TMA_PIPE2 (0|force|auto)
RowCufftdxMode row_cufftdx_mode();     // CONVERSE2D_ROW_CUFFTDX (0|portable|force|auto)
PolyphaseMode polyphase_mode();        // CONVERSE2D_POLYPHASE
PolyphaseTrainMode polyphase_train_mode(); // CONVERSE2D_POLYPHASE_TRAIN
int polyphase_train_recompute_override();  // CONVERSE2D_POLYPHASE_TRAIN_RECOMPUTE (-1=auto, 0/1/2)
int alias_column_train_override();         // CONVERSE2D_ALIAS_COLUMN_TRAIN (-1=auto, 0=off, 1=on)

// Internal diagnostic / experimental switches (not part of the stable user API;
// retained temporarily pending ablation before potential removal from builds).
namespace internal_diagnostic {
int polyphase_chunk_override();           // CONVERSE2D_POLYPHASE_CHUNK (0=auto)
int polyphase_train_chunk_fwd_override(); // CONVERSE2D_POLYPHASE_TRAIN_CHUNK_FWD (0=auto)
int polyphase_train_chunk_bwd_override(); // CONVERSE2D_POLYPHASE_TRAIN_CHUNK_BWD (0=auto)
int8_t otf_precision_override();          // CONVERSE2D_OTF_PRECISION (-1=default, 0=fp32, 1=df64, 2=fp64)
} // namespace internal_diagnostic

} // namespace converse2d::config
