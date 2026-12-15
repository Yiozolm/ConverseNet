#include "config.h"

#include <cstdlib>
#include <cstring>

namespace converse2d::config {
namespace {

inline unsigned char ascii_lower(unsigned char c) {
    return (c >= 'A' && c <= 'Z') ? static_cast<unsigned char>(c + ('a' - 'A')) : c;
}

// Zero-allocation ASCII case-insensitive equality against a lowercase literal.
bool ieq(const char *s, const char *lit_lower) {
    if (!s)
        return false;
    while (*s && *lit_lower) {
        if (ascii_lower(static_cast<unsigned char>(*s)) !=
            static_cast<unsigned char>(*lit_lower))
            return false;
        ++s;
        ++lit_lower;
    }
    return *s == '\0' && *lit_lower == '\0';
}

bool env_flag_default_on(const char *name) {
    const char *v = std::getenv(name);
    if (!v || !*v)
        return true;
    return !(v[0] == '0' && v[1] == '\0');
}

int parse_positive_int_env(const char *name) {
    const char *env = std::getenv(name);
    if (!env || !env[0])
        return 0;
    const int v = std::atoi(env);
    return v > 0 ? v : 0;
}

} // namespace

const char *inference_path_env() {
    return std::getenv("CONVERSE2D_INFERENCE_PATH");
}

const char *training_path_env() {
    return std::getenv("CONVERSE2D_TRAINING_PATH");
}

bool amp_mode_mixed_io() {
    const char *amp = std::getenv("CONVERSE2D_AMP_MODE");
    if (!amp || !*amp)
        return false;
    return ieq(amp, "io") || ieq(amp, "branch") || ieq(amp, "full");
}

int scaled_spectrum_mode_raw() {
    const char *flag = std::getenv("CONVERSE2D_SCALED_SPECTRUM");
    if (!flag || !*flag)
        return 1;
    if (ieq(flag, "0") || ieq(flag, "off") || ieq(flag, "false") || ieq(flag, "no"))
        return 0;
    if (ieq(flag, "force") || ieq(flag, "always") || ieq(flag, "2"))
        return 2;
    return 1;
}

bool tma_enabled() {
    return env_flag_default_on("CONVERSE2D_TMA");
}

bool pdl_enabled() {
    static const bool enabled = env_flag_default_on("CONVERSE2D_PDL");
    return enabled;
}

TmaPipe2Mode tma_pipe2_mode() {
    const char *mode = std::getenv("CONVERSE2D_TMA_PIPE2");
    if (!mode || !*mode)
        return TmaPipe2Mode::Auto;
    if (std::strcmp(mode, "0") == 0)
        return TmaPipe2Mode::Off;
    if (std::strcmp(mode, "force") == 0)
        return TmaPipe2Mode::Force;
    return TmaPipe2Mode::Auto;
}

RowCufftdxMode row_cufftdx_mode() {
    const char *mode = std::getenv("CONVERSE2D_ROW_CUFFTDX");
    if (!mode || !*mode)
        return RowCufftdxMode::Auto;
    if (std::strcmp(mode, "0") == 0)
        return RowCufftdxMode::Off;
    if (std::strcmp(mode, "portable") == 0)
        return RowCufftdxMode::Portable;
    if (std::strcmp(mode, "force") == 0)
        return RowCufftdxMode::Force;
    return RowCufftdxMode::Auto;
}

PolyphaseMode polyphase_mode() {
    const char *env = std::getenv("CONVERSE2D_POLYPHASE");
    if (!env || !env[0])
        return PolyphaseMode::Auto;
    if (ieq(env, "0") || ieq(env, "off") || ieq(env, "false") || ieq(env, "none"))
        return PolyphaseMode::Off;
    if (ieq(env, "form1_hot") || ieq(env, "f1_hot") || ieq(env, "hot"))
        return PolyphaseMode::Form1Hot;
    if (ieq(env, "form1") || ieq(env, "f1"))
        return PolyphaseMode::Form1;
    if (ieq(env, "form2b") || ieq(env, "f2b"))
        return PolyphaseMode::Form2b;
    return PolyphaseMode::Auto;
}

PolyphaseTrainMode polyphase_train_mode() {
    const char *env = std::getenv("CONVERSE2D_POLYPHASE_TRAIN");
    if (!env || !env[0])
        return PolyphaseTrainMode::Auto;
    if (ieq(env, "0") || ieq(env, "off") || ieq(env, "false") || ieq(env, "none"))
        return PolyphaseTrainMode::Off;
    if (ieq(env, "form1") || ieq(env, "f1"))
        return PolyphaseTrainMode::ForceForm1;
    if (ieq(env, "form2b") || ieq(env, "f2b"))
        return PolyphaseTrainMode::ForceForm2b;
    if (ieq(env, "1") || ieq(env, "force") || ieq(env, "on") || ieq(env, "true"))
        return PolyphaseTrainMode::Force;
    return PolyphaseTrainMode::Auto;
}

int polyphase_train_recompute_override() {
    const char *env = std::getenv("CONVERSE2D_POLYPHASE_TRAIN_RECOMPUTE");
    if (!env || !env[0] || ieq(env, "auto"))
        return -1;
    if (ieq(env, "0") || ieq(env, "off") || ieq(env, "false") || ieq(env, "none") || ieq(env, "save"))
        return 0;
    if (ieq(env, "2") || ieq(env, "all") || ieq(env, "zero"))
        return 2;
    if (ieq(env, "1") || ieq(env, "on") || ieq(env, "true") || ieq(env, "yz"))
        return 1;
    return -1;
}

int alias_column_train_override() {
    const char *env = std::getenv("CONVERSE2D_ALIAS_COLUMN_TRAIN");
    if (!env)
        return -1;
    if (env[0] == '1' && env[1] == '\0')
        return 1;
    if (env[0] == '0' && env[1] == '\0')
        return 0;
    return -1;
}

namespace internal_diagnostic {

int polyphase_chunk_override() {
    return parse_positive_int_env("CONVERSE2D_POLYPHASE_CHUNK");
}

int polyphase_train_chunk_fwd_override() {
    return parse_positive_int_env("CONVERSE2D_POLYPHASE_TRAIN_CHUNK_FWD");
}

int polyphase_train_chunk_bwd_override() {
    return parse_positive_int_env("CONVERSE2D_POLYPHASE_TRAIN_CHUNK_BWD");
}

int8_t otf_precision_override() {
    const char *env = std::getenv("CONVERSE2D_OTF_PRECISION");
    if (!env || !env[0])
        return -1;
    if (ieq(env, "0") || ieq(env, "off") || ieq(env, "fp32") || ieq(env, "legacy"))
        return 0;
    if (ieq(env, "df64") || ieq(env, "1") || ieq(env, "pair"))
        return 1;
    if (ieq(env, "fp64") || ieq(env, "2") || ieq(env, "double"))
        return 2;
    return -1;
}

} // namespace internal_diagnostic

} // namespace converse2d::config
