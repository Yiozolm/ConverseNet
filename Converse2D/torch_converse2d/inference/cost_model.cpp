#include "cost_model.h"

#include <cctype>
#include <cstdlib>
#include <string>

#ifdef CONVERSE2D_WITH_CUDA
#include "../core/cufftdx_row_tma.h"
#include "cufftdx_infer.h"
#include "polyphase_inference.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <unordered_map>
#include <vector>
#endif

namespace converse2d::inference {

ScaledSpectrumMode scaled_spectrum_mode() {
    const char *flag = std::getenv("CONVERSE2D_SCALED_SPECTRUM");
    if (!flag || !*flag)
        return ScaledSpectrumMode::Auto;
    std::string v(flag);
    for (char &ch : v)
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (v == "0" || v == "off" || v == "false" || v == "no")
        return ScaledSpectrumMode::Off;
    if (v == "force" || v == "always" || v == "2")
        return ScaledSpectrumMode::Force;
    return ScaledSpectrumMode::Auto;
}

#ifdef CONVERSE2D_WITH_CUDA
namespace ff = converse2d::fixed_filter;

namespace {

// Hardware-aware semi-analytical cost model constants (architecture-agnostic
// global scalars; sensitivity-verified across sm_75/80/89/90/120).
constexpr double kL2EffFrac = 0.72;
constexpr double kPersistCapFrac = 0.56;
constexpr double kOccHalfWarps = 8.0;
constexpr double kDramEff = 0.80;
constexpr double kFftEff = 0.20;
constexpr double kL2BytesPerCycleSm = 24.0;
constexpr double kDedicatedDualPipeFactor = 1.35;
constexpr double kLaunchUs = 3.50;
constexpr double kPersistSetupUs = 3.0;
constexpr size_t kMaxPlanCacheEntries = 512;

struct HwRates {
    double sm = 1.0;
    double core_ghz = 1.0;
    double sm_fft_flops_per_us = 1.0;
    double sm_smem_bytes_per_us = 1.0;
    double b_dram_bp_us = 1.0;
    double b_l2_bp_us = 1.0;
    double l2_bytes = 0.0;
    double persist_max = 0.0;
    double win_max = 0.0;
};

int ceil_div_int(int a, int b) { return (a + b - 1) / b; }
int align_up_int(int a, int unit) { return ceil_div_int(a, unit) * unit; }
int64_t ceil_div_i64(int64_t a, int64_t b) { return (a + b - 1) / b; }

bool is_factorized_height(int64_t h) {
    static constexpr int kHeights[] = {30, 48, 132, 260, 264, 300, 516, 520, 768, 1152, 1536};
    return std::find(std::begin(kHeights), std::end(kHeights), h) != std::end(kHeights);
}

double radix_flops(int64_t d) {
    if (d == 3) return 8.0;
    if (d == 5) return 10.0;
    if (d == 7) return 14.0;
    return 2.2 * static_cast<double>(d);
}

double c2c_fft_flops(int64_t n) {
    if (n <= 1)
        return 0.0;
    int64_t x = n;
    int c2 = 0;
    while ((x & 1) == 0) {
        ++c2;
        x >>= 1;
    }
    double per_elem = (c2 / 2) * 8.5 + (c2 % 2) * 5.0;
    for (int64_t d = 3; d * d <= x; d += 2) {
        while (x % d == 0) {
            per_elem += radix_flops(d);
            x /= d;
        }
    }
    if (x > 1)
        per_elem += radix_flops(x);
    return static_cast<double>(n) * per_elem;
}

double r2c_fft_flops(int64_t w) {
    if ((w & 1) == 0)
        return c2c_fft_flops(w / 2) + 4.0 * static_cast<double>(w);
    return 0.5 * c2c_fft_flops(w) + 4.0 * static_cast<double>(w);
}

HwRates resolve_hw_rates(const runtime::HardwareProfile &hw) {
    HwRates r{};
    r.sm = std::max(1.0, static_cast<double>(hw.sm_count));
    r.core_ghz = std::max(0.5, static_cast<double>(hw.core_clock_khz) * 1e-6);
    const double cores_per_sm = static_cast<double>(hw.cores_per_sm > 0 ? hw.cores_per_sm : 128);
    const double peak_dram_gbps =
        2.0 * (static_cast<double>(hw.mem_clock_khz) * 1e-6) *
        (static_cast<double>(hw.mem_bus_width) / 8.0);
    const double sm_peak_fma_flops_per_us = cores_per_sm * 2.0 * r.core_ghz * 1e3;

    // Full-slot SMs with 64 dedicated FP32 + 64 dedicated INT32 units (cc 7.0/8.0)
    // avoid INT32/FP32 issue contention on the shared second pipe of 128-core SMs.
    const double pipe_factor =
        (cores_per_sm <= 64.0 && hw.max_threads_per_sm > 1024) ? kDedicatedDualPipeFactor : 1.0;

    r.sm_fft_flops_per_us = std::max(1.0, kFftEff * pipe_factor * sm_peak_fma_flops_per_us);
    r.sm_smem_bytes_per_us = std::max(1.0, 64.0 * r.core_ghz * 1e3);
    r.b_dram_bp_us = std::max(1.0, kDramEff * std::max(peak_dram_gbps, 50.0) * 1e3);
    r.b_l2_bp_us = std::max(1.0, r.sm * kL2BytesPerCycleSm * r.core_ghz * 1e3);
    r.l2_bytes = static_cast<double>(std::max(0, hw.l2_bytes));
    r.persist_max = static_cast<double>(std::max(0, hw.persist_max));
    r.win_max = static_cast<double>(std::max(0, hw.win_max));
    return r;
}

double l2_hit_fraction(double working_inter, double working_io, bool use_persist,
                       const HwRates &hw) {
    if (working_inter <= 0.0)
        return 1.0;
    if (hw.l2_bytes <= 0.0)
        return 0.0;

    double effective_cap = kL2EffFrac * hw.l2_bytes;
    if (use_persist && hw.persist_max > 0.0 && hw.win_max > 0.0) {
        const double cap = std::min({hw.persist_max, hw.win_max, kPersistCapFrac * hw.l2_bytes});
        if (working_inter <= cap)
            return 1.0;
        const double rem_l2 = std::max(0.0, kL2EffFrac * hw.l2_bytes - cap);
        effective_cap = cap + rem_l2;
    }
    const double denom = std::max(1.0, working_inter + 0.5 * working_io);
    return std::min(1.0, effective_cap / denom);
}

double occ_efficiency(double active_warps_per_sm) {
    const double w = std::max(1.0, active_warps_per_sm);
    return w / (w + kOccHalfWarps);
}

double wave_compute_us(int64_t n_ctas, int r_k, int warps_per_cta,
                       double cta_flops, double cta_smem_bytes, double cta_barriers,
                       const HwRates &hw, int64_t persistent_items = 0) {
    const int64_t sm = std::max<int64_t>(1, static_cast<int64_t>(hw.sm));
    const int r = std::max(1, r_k);
    const int w_cta = std::max(1, warps_per_cta);
    const double sync_us = (cta_barriers * 32.0) / (hw.core_ghz * 1e3);

    auto block_group_us = [&](int active_ctas) {
        const double eta = occ_efficiency(static_cast<double>(active_ctas * w_cta));
        return std::max((static_cast<double>(active_ctas) * cta_flops) / (hw.sm_fft_flops_per_us * eta),
                        (static_cast<double>(active_ctas) * cta_smem_bytes) / (hw.sm_smem_bytes_per_us * eta)) +
               sync_us;
    };

    if (persistent_items > 0)
        return static_cast<double>(ceil_div_i64(persistent_items, sm)) * block_group_us(1);
    if (n_ctas <= 0)
        return 0.0;

    const int64_t ctas_on_busiest_sm = ceil_div_i64(n_ctas, sm);
    const int64_t full_waves = ctas_on_busiest_sm / r;
    const int64_t rem_ctas = ctas_on_busiest_sm % r;
    double total = static_cast<double>(full_waves) * block_group_us(r);
    if (rem_ctas > 0)
        total += block_group_us(static_cast<int>(rem_ctas));
    return total;
}

double tap_solve_flops_per_bin(int kh) { return 4.0 * static_cast<double>(kh) + 18.0; }
double scaled_pack_flops(bool uses_tma) { return uses_tma ? 10.0 : 26.0; }
double scaled_unpack_flops(bool uses_tma) { return uses_tma ? 5.0 : 16.0; }

struct StageOcc {
    int r = 1;
    int warps = 8;
    int rows_or_cols = 0;
    bool uses_tma = false;
    bool active_pipe2 = false;
};

StageOcc resolve_stage_occ(const runtime::HardwareProfile &hw,
                           const KernelStageAttrs &attrs,
                           int default_r, int default_warps) {
    StageOcc out{};
    if (attrs.threads > 0) {
        out.r = std::max(1, compute_active_blocks_per_sm(hw, attrs));
        const int ws = hw.warp_size > 0 ? hw.warp_size : 32;
        out.warps = std::max(1, ceil_div_int(attrs.threads, ws));
        out.rows_or_cols = attrs.rows_or_cols;
        out.uses_tma = attrs.uses_tma;
        out.active_pipe2 = attrs.can_pipe2 && (attrs.force_pipe2 || out.r == 1);
    } else {
        out.r = default_r;
        out.warps = default_warps;
    }
    return out;
}

double mem_stage_us(double d_bytes, double a_bytes, double comp_us, const HwRates &hw,
                    double launches = 1.0) {
    return launches * kLaunchUs +
           std::max({d_bytes / hw.b_dram_bp_us, a_bytes / hw.b_l2_bp_us, comp_us});
}

// -----------------------------------------------------------------------------
// Single-pass SMEM fused & folded fallback models (s=1)
// -----------------------------------------------------------------------------
double predict_single_pass_us(S1Path path, bool is_fused_pad,
                              int64_t H0, int64_t W0, int64_t H, int64_t W,
                              int64_t planes, int64_t C, int kh, int64_t io_bytes,
                              bool needs_align_clone,
                              const StageOcc &occ, const HwRates &hw) {
    const int64_t half = W / 2 + 1;
    const double v_io = static_cast<double>(H0 * W0 * io_bytes);
    const double v_taps_total = static_cast<double>(C * half * kh * 8 + H * 8);
    const double h_taps = std::min(1.0, (kL2EffFrac * hw.l2_bytes) / std::max(1.0, v_taps_total));

    double cta_flops = 0.0;
    double cta_smem = 0.0;
    double cta_barriers = 12.0;
    const double fpb = (H == 128 || W == 128) ? 16.0 : 8.0;
    if (path == S1Path::ZSplit) {
        cta_flops =
            (static_cast<double>(H) / 2.0) * 2.0 * c2c_fft_flops(W) +
            static_cast<double>(half) * (2.0 * c2c_fft_flops(H) + static_cast<double>(H) * tap_solve_flops_per_bin(kh)) +
            8.0 * static_cast<double>(H * W);
        cta_smem = 2.0 * static_cast<double>(H * W) * 4.0 +
                   4.0 * static_cast<double>(H * half) * 8.0 +
                   2.0 * static_cast<double>(H * W) * 8.0;
    } else if (path == S1Path::FusedGen) {
        cta_flops =
            static_cast<double>(H) * 2.0 * r2c_fft_flops(W) +
            static_cast<double>(half) * (2.0 * c2c_fft_flops(H) + static_cast<double>(H) * tap_solve_flops_per_bin(kh));
        cta_smem = 4.0 * static_cast<double>(H * half) * 8.0 + 2.0 * static_cast<double>(H * W) * 8.0;
        cta_barriers = 4.0 + 3.0 * (2.0 * static_cast<double>(H) / fpb + static_cast<double>(half) / fpb);
    } else { // LoopHalf
        cta_flops =
            static_cast<double>(H) * 2.0 * r2c_fft_flops(W) +
            static_cast<double>(half) * (2.0 * c2c_fft_flops(H) + static_cast<double>(H) * tap_solve_flops_per_bin(kh)) +
            2.0 * static_cast<double>(H * half) * (scaled_pack_flops(true) + scaled_unpack_flops(true));
        cta_smem = 4.0 * static_cast<double>(H * half) * 4.0 +
                   2.0 * static_cast<double>(H * W) * 8.0 +
                   4.0 * static_cast<double>(H + half) * 4.0;
        cta_barriers = 6.0 + 5.0 * (2.0 * static_cast<double>(H) / fpb + static_cast<double>(half) / fpb);
    }
    if (is_fused_pad)
        cta_flops += 10.0 * static_cast<double>(H * W);

    const double a_bytes = static_cast<double>(planes) * 2.0 * v_io + v_taps_total;
    const double d_bytes = static_cast<double>(planes) * 2.0 * v_io + (1.0 - h_taps) * v_taps_total;
    const double t_comp = wave_compute_us(planes, occ.r, occ.warps, cta_flops, cta_smem, cta_barriers, hw);
    double total = mem_stage_us(d_bytes, a_bytes, t_comp, hw);

    if (needs_align_clone) {
        const double copy_bytes = static_cast<double>(planes) * v_io;
        const double h_cp = l2_hit_fraction(copy_bytes, copy_bytes, false, hw);
        total += mem_stage_us(copy_bytes * (2.0 - h_cp), 2.0 * copy_bytes, 0.0, hw);
    }
    return total;
}

double predict_fallback_folded_us(int64_t H, int64_t W, int64_t planes, int64_t C,
                                  int64_t io_bytes, const HwRates &hw) {
    const int64_t half = W / 2 + 1;
    const double v_io = static_cast<double>(H * W * io_bytes);
    const double v_fp32 = static_cast<double>(H * W * 4);
    const double v_spec = static_cast<double>(H * half * 8);
    const double v_fb = static_cast<double>(C * H * half * 8);
    const int64_t hw_elems = H * W;
    const bool pow2 = (hw_elems > 0) && ((hw_elems & (hw_elems - 1)) == 0);

    const double p = static_cast<double>(planes);
    const double w_folded = p * (2.0 * v_fp32 + 2.0 * v_spec) + v_fb;
    const double miss = 1.0 - l2_hit_fraction(w_folded, p * 2.0 * v_io, false, hw);
    const double cufft_eff = pow2 ? 0.70 : 0.55;
    const double rfft_row_comp = p * static_cast<double>(H) * r2c_fft_flops(W) /
                                 (hw.sm * hw.sm_fft_flops_per_us * cufft_eff);
    const double rfft_col_comp = p * static_cast<double>(half) * c2c_fft_flops(H) /
                                 (hw.sm * hw.sm_fft_flops_per_us * cufft_eff);
    const double h_fb = std::min(1.0, (kL2EffFrac * hw.l2_bytes) / std::max(1.0, v_fb));

    const double s_cast = 2.0 * mem_stage_us(p * (v_io + miss * v_fp32), p * (v_io + v_fp32), 0.0, hw);
    const double s_row = 2.0 * mem_stage_us(p * miss * (v_fp32 + v_spec), p * (v_fp32 + v_spec), rfft_row_comp, hw);
    const double s_col = 2.0 * mem_stage_us(p * 2.0 * miss * v_spec, p * 2.0 * v_spec, rfft_col_comp, hw, 2.0);
    const double s_corr = mem_stage_us(
        p * 2.0 * miss * v_spec + (1.0 - h_fb) * v_fb,
        p * 2.0 * v_spec + v_fb,
        p * static_cast<double>(half * H) * 18.0 / (hw.sm * hw.sm_fft_flops_per_us * cufft_eff),
        hw, 4.0);
    const double s_mul = pow2 ? 0.0 : mem_stage_us(p * 2.0 * miss * v_fp32, p * 2.0 * v_fp32, 0.0, hw);
    return s_cast + s_row + s_col + s_corr + s_mul;
}

// -----------------------------------------------------------------------------
// Unified three-pass row-column engine (shared by s=1 unpadded, s=1 padded,
// s=2/3 explicit prior, and s=2/3 implicit nearest prior)
// -----------------------------------------------------------------------------
struct ThreePassSpec {
    int64_t planes = 1;
    bool has_lr = false;
    bool skip_r2c = false;
    bool fused_row_io = true;
    bool allow_persist = true;

    // Per-plane byte volumes (and integer equivalents for chunk generation)
    double v_io_r2c = 0.0;
    double v_io_c2r = 0.0;
    double v_io_tmp = 0.0;
    double v_spec = 0.0;
    double v_scale_row = 0.0;
    double v_scale_col = 0.0;
    double v_lr_io = 0.0;
    double v_lr_f32 = 0.0;
    double v_fy = 0.0;
    double v_taps_total = 0.0;
    double taps_per_plane = 0.0;
    int64_t plane_bytes_i64 = 0;
    int64_t spec_bytes_i64 = 0;
    int64_t io_plane_bytes_i64 = 0;

    // Stage 0 (LR 2D cuFFT, active only when has_lr == true)
    double lr_fft_flops_per_plane = 0.0;
    double cufft_eff_lr = 0.70;
    double lr_launches = 2.0;

    // Stage 1 / 3 (HR row transforms)
    int64_t row_ctas_per_plane = 1;
    StageOcc occ_r2c{};
    double r2c_cta_flops = 0.0, r2c_cta_smem = 0.0, r2c_barriers = 2.0;
    StageOcc occ_c2r{};
    double c2r_cta_flops = 0.0, c2r_cta_smem = 0.0, c2r_barriers = 2.0;

    // Stage 2 (Column FFT * G * IFFT)
    int64_t col_groups = 1;
    StageOcc occ_col{};
    double col_cta_flops = 0.0, col_cta_smem = 0.0, col_barriers = 5.0;
};

struct ThreePassBest {
    int64_t chunk = 1;
    bool use_persist = false;
    size_t window_bytes = 0;
    double pred_us = std::numeric_limits<double>::infinity();
};

std::vector<int64_t> candidate_chunks(int64_t planes, int64_t plane_bytes,
                                      int64_t persist_bytes, int64_t io_plane_bytes,
                                      int64_t groups, int sm_count, int r_col,
                                      const runtime::HardwareProfile &hw,
                                      bool allow_persist) {
    const int64_t cap_planes = std::min(planes, ff::kMaxGridY);
    std::vector<int64_t> chunks;
    chunks.reserve(16);
    auto add = [&](int64_t c) {
        if (c >= 1 && c <= cap_planes)
            chunks.push_back(c);
    };
    auto add_balanced = [&](int64_t max_c) {
        if (max_c < 1)
            return;
        max_c = std::min(max_c, cap_planes);
        const int64_t nchunks = ceil_div_i64(planes, max_c);
        const int64_t bal = ceil_div_i64(planes, nchunks);
        add(bal);
        if (groups > 0 && sm_count > 0 && r_col > 0 && bal < max_c) {
            const int64_t wave_ctas = static_cast<int64_t>(sm_count) * r_col;
            const int64_t k_start = ceil_div_i64(bal * groups, wave_ctas);
            const int64_t c_wave = (k_start * wave_ctas) / groups;
            if (c_wave >= bal && c_wave <= max_c)
                add(c_wave);
        }
    };

    add(cap_planes);
    for (int64_t div : {int64_t{2}, int64_t{3}, int64_t{4}}) {
        if (planes >= div)
            add(ceil_div_i64(planes, div));
    }
    if (hw.l2_bytes > 0 && plane_bytes > 0) {
        const int64_t b56 = static_cast<int64_t>(kPersistCapFrac * static_cast<double>(hw.l2_bytes));
        add_balanced(b56 / plane_bytes);

        const int64_t b72 = static_cast<int64_t>(kL2EffFrac * static_cast<double>(hw.l2_bytes));
        add_balanced(b72 / plane_bytes);
        const int64_t denom_eff = std::max<int64_t>(1, plane_bytes + io_plane_bytes / 2);
        add_balanced(b72 / denom_eff);

        if (allow_persist && hw.persist_max > 0 && hw.win_max > 0 && persist_bytes > 0) {
            const int64_t p_cap = std::min<int64_t>({hw.persist_max, hw.win_max, b56});
            add_balanced(p_cap / persist_bytes);
        }
    }
    std::sort(chunks.begin(), chunks.end());
    chunks.erase(std::unique(chunks.begin(), chunks.end()), chunks.end());
    return chunks;
}

double row_stage_us(bool fused_io, int64_t cj_i, double v_io, double v_tmp,
                    double v_spec, double v_scale, double miss,
                    int64_t row_ctas_per_plane, const StageOcc &occ,
                    double cta_flops, double cta_smem, double cta_barriers,
                    const HwRates &hw) {
    const double cj = static_cast<double>(cj_i);
    const double t_comp = wave_compute_us(cj_i * row_ctas_per_plane, occ.r, occ.warps,
                                          cta_flops, cta_smem, cta_barriers, hw);
    if (!fused_io) {
        const double t_cast = mem_stage_us(cj * (v_io + miss * v_tmp), cj * (v_io + v_tmp), 0.0, hw);
        const double t_row = mem_stage_us(miss * cj * (v_tmp + v_spec), cj * (v_tmp + v_spec), t_comp, hw);
        return t_cast + t_row;
    }
    return mem_stage_us(cj * v_io + miss * cj * (v_spec + v_scale),
                        cj * (v_io + v_spec + v_scale), t_comp, hw);
}

double predict_three_pass_us(const ThreePassSpec &s, int64_t chunk, bool use_persist,
                             const HwRates &hw) {
    const double h_taps = std::min(1.0, (kL2EffFrac * hw.l2_bytes) / std::max(1.0, s.v_taps_total));
    const double w_inter_p = s.v_spec + s.v_scale_row + s.v_scale_col + s.v_fy + s.v_lr_f32 + s.v_io_tmp;
    const double w_io_p = s.v_lr_io + (s.skip_r2c ? 0.0 : s.v_io_r2c) + s.v_io_c2r;
    const double z_passes = s.skip_r2c ? 1.0 : 2.0;

    double total_us = use_persist ? kPersistSetupUs : 0.0;
    const int64_t c_step = std::clamp<int64_t>(chunk, 1, std::min(s.planes, ff::kMaxGridY));
    const int64_t sm_i = std::max<int64_t>(1, static_cast<int64_t>(hw.sm));

    for (int64_t first = 0; first < s.planes; first += c_step) {
        const int64_t cj_i = std::min(c_step, s.planes - first);
        const double cj = static_cast<double>(cj_i);
        const double miss = 1.0 - l2_hit_fraction(cj * w_inter_p, cj * w_io_p, use_persist, hw);

        const double taps_chunk_l2 = std::min(s.v_taps_total, cj * s.taps_per_plane);
        const double taps_chunk_dram = (first == 0) ? (1.0 - h_taps) * taps_chunk_l2 : 0.0;

        if (s.has_lr) {
            const double lr_comp =
                (cj * s.lr_fft_flops_per_plane) / (hw.sm * hw.sm_fft_flops_per_us * s.cufft_eff_lr);
            if (s.v_lr_f32 > 0.0) {
                const double s0_cast = mem_stage_us(
                    cj * (s.v_lr_io + miss * s.v_lr_f32), cj * (s.v_lr_io + s.v_lr_f32), 0.0, hw);
                const double s0_fft = mem_stage_us(
                    cj * miss * (s.v_lr_f32 + s.v_fy), cj * (s.v_lr_f32 + s.v_fy), lr_comp, hw, s.lr_launches);
                total_us += s0_cast + s0_fft;
            } else {
                const double s0_fft = mem_stage_us(
                    cj * (s.v_lr_io + miss * s.v_fy), cj * (s.v_lr_io + s.v_fy), lr_comp, hw, s.lr_launches);
                total_us += s0_fft;
            }
        }

        if (!s.skip_r2c) {
            total_us += row_stage_us(
                s.fused_row_io, cj_i, s.v_io_r2c, s.v_io_tmp, s.v_spec, s.v_scale_row, miss,
                s.row_ctas_per_plane, s.occ_r2c, s.r2c_cta_flops, s.r2c_cta_smem, s.r2c_barriers, hw);
        }

        const int64_t col_items = cj_i * s.col_groups;
        const int64_t pipe2_items = (s.occ_col.active_pipe2 && col_items >= 2 * sm_i) ? col_items : 0;
        const double col_mem = cj * (z_passes * s.v_spec + s.v_scale_row + s.v_scale_col + s.v_fy);
        const double t_comp_col = wave_compute_us(
            col_items, s.occ_col.r, s.occ_col.warps,
            s.col_cta_flops, s.col_cta_smem, s.col_barriers, hw, pipe2_items);
        total_us += mem_stage_us(miss * col_mem + taps_chunk_dram, col_mem + taps_chunk_l2, t_comp_col, hw);

        total_us += row_stage_us(
            s.fused_row_io, cj_i, s.v_io_c2r, s.v_io_tmp, s.v_spec, s.v_scale_col, miss,
            s.row_ctas_per_plane, s.occ_c2r, s.c2r_cta_flops, s.c2r_cta_smem, s.c2r_barriers, hw);
    }
    return total_us;
}

ThreePassBest optimize_three_pass(const ThreePassSpec &s, const runtime::HardwareProfile &hw,
                                  const HwRates &rates) {
    const bool can_persist = s.allow_persist && hw.persist_max > 0 && hw.win_max > 0;
    const auto chunks = candidate_chunks(s.planes, s.plane_bytes_i64, s.spec_bytes_i64,
                                         s.io_plane_bytes_i64, s.col_groups,
                                         hw.sm_count, s.occ_col.r, hw, can_persist);
    const int64_t persist_cap = can_persist
        ? std::min<int64_t>({hw.persist_max, hw.win_max,
                             static_cast<int64_t>(kPersistCapFrac * static_cast<double>(hw.l2_bytes))})
        : 0;

    ThreePassBest best{};
    for (int64_t c : chunks) {
        const double us_nop = predict_three_pass_us(s, c, false, rates);
        if (us_nop < best.pred_us)
            best = ThreePassBest{c, false, 0, us_nop};
        if (can_persist) {
            const int64_t z_bytes = c * s.spec_bytes_i64;
            if (z_bytes > 0 && z_bytes <= persist_cap) {
                const double us_p = predict_three_pass_us(s, c, true, rates);
                if (us_p < best.pred_us) {
                    best = ThreePassBest{c, true,
                                         static_cast<size_t>(std::min<int64_t>(z_bytes, hw.win_max)), us_p};
                }
            }
        }
    }
    return best;
}

ThreePassSpec build_s1_three_pass_spec(bool scaled, bool is_fused_pad, bool row_dx,
                                       int64_t H0, int64_t W0, int64_t H, int64_t W,
                                       int64_t planes, int64_t C, int kh, int64_t io_bytes,
                                       int64_t pitch, int64_t col_groups,
                                       const StageOcc &occ_r2c, const StageOcc &occ_col,
                                       const StageOcc &occ_c2r) {
    ThreePassSpec s{};
    const int64_t half = W / 2 + 1;
    const int64_t spec_elem = scaled ? 4 : 8;
    const bool fused_io = is_fused_pad || row_dx;

    s.planes = planes;
    s.has_lr = false;
    s.skip_r2c = false;
    s.fused_row_io = fused_io;
    s.allow_persist = !is_fused_pad;

    s.v_io_r2c = static_cast<double>(H0 * W0 * io_bytes);
    s.v_io_c2r = s.v_io_r2c;
    s.v_io_tmp = fused_io ? 0.0 : static_cast<double>(H * W * 4);
    s.v_spec = static_cast<double>(H * pitch * spec_elem);
    s.v_scale_row = scaled ? static_cast<double>(H * 4) : 0.0;
    s.v_scale_col = scaled ? static_cast<double>(half * 4) : 0.0;
    s.v_taps_total = static_cast<double>(C * half * kh * 8 + H * 8);
    s.taps_per_plane = static_cast<double>(half * kh * 8);

    s.spec_bytes_i64 = H * pitch * spec_elem;
    const int64_t scale_bytes = scaled ? (H + half) * 4 : 0;
    const int64_t io_tmp_bytes = fused_io ? 0 : H * W * 4;
    s.plane_bytes_i64 = s.spec_bytes_i64 + scale_bytes + io_tmp_bytes;
    s.io_plane_bytes_i64 = 2 * H0 * W0 * io_bytes;

    const int64_t rows_per_blk = occ_r2c.rows_or_cols > 0
        ? static_cast<int64_t>(occ_r2c.rows_or_cols) : (W >= 512 ? 4 : 8);
    s.row_ctas_per_plane = ceil_div_i64(H, rows_per_blk);
    const double rows_per_cta = static_cast<double>(H) / static_cast<double>(std::max<int64_t>(1, s.row_ctas_per_plane));
    s.col_groups = std::max<int64_t>(1, col_groups);
    const double cols_per_cta = static_cast<double>(half) / static_cast<double>(s.col_groups);
    const bool factorized = is_factorized_height(H);
    const double pad_extra = is_fused_pad ? (10.0 * rows_per_cta * static_cast<double>(W)) : 0.0;
    const bool row_tma = is_fused_pad ? true : occ_r2c.uses_tma;
    const bool col_tma = is_fused_pad ? true : occ_col.uses_tma;

    s.occ_r2c = occ_r2c;
    s.r2c_cta_flops = rows_per_cta * r2c_fft_flops(W) + pad_extra +
                      (scaled ? rows_per_cta * static_cast<double>(half) * scaled_pack_flops(row_tma) : 0.0);
    s.r2c_cta_smem = rows_per_cta * static_cast<double>(W) * 8.0 +
                     (scaled ? rows_per_cta * static_cast<double>(half) * 4.0 : 0.0);
    s.r2c_barriers = scaled ? (row_tma ? 3.0 : 5.0) : 2.0;

    s.occ_c2r = occ_c2r;
    s.c2r_cta_flops = rows_per_cta * r2c_fft_flops(W) + pad_extra +
                      (scaled ? rows_per_cta * static_cast<double>(half) * scaled_unpack_flops(row_tma) : 0.0);
    s.c2r_cta_smem = s.r2c_cta_smem;
    s.c2r_barriers = s.r2c_barriers;

    const double col_fft_base = 2.0 * c2c_fft_flops(H) * (factorized ? 1.35 : 1.0);
    s.occ_col = occ_col;
    s.col_cta_flops = cols_per_cta * (
        col_fft_base + static_cast<double>(H) * tap_solve_flops_per_bin(kh) +
        (scaled ? static_cast<double>(H) * (scaled_pack_flops(col_tma) + scaled_unpack_flops(col_tma)) : 0.0));
    s.col_cta_smem = 2.0 * static_cast<double>(H) * cols_per_cta * static_cast<double>(spec_elem) +
                     2.0 * static_cast<double>(H) * cols_per_cta * (factorized ? 16.0 : 10.0) +
                     (scaled ? static_cast<double>(H) * 8.0 : 0.0);
    s.col_barriers = (scaled ? (col_tma ? 7.0 : 10.0) : 5.0) + (factorized ? 8.0 : 0.0);
    return s;
}

ThreePassSpec build_alias_three_pass_spec(bool scaled, bool nearest, bool hr_row_dx,
                                          int64_t H, int64_t W, int64_t scale,
                                          int64_t planes, int64_t C, int kh, int64_t io_bytes,
                                          int64_t pitch, int64_t alias_groups,
                                          const StageOcc &occ_r2c, const StageOcc &occ_col,
                                          const StageOcc &occ_c2r) {
    ThreePassSpec s{};
    const int64_t Hs = H * scale, Ws = W * scale;
    const int64_t lr_half = W / 2 + 1, hr_half = Ws / 2 + 1;
    const int64_t spec_elem = scaled ? 4 : 8;

    s.planes = planes;
    s.has_lr = true;
    s.skip_r2c = nearest;
    s.fused_row_io = hr_row_dx;
    s.allow_persist = true;

    s.v_io_r2c = static_cast<double>(Hs * Ws * io_bytes);
    s.v_io_c2r = s.v_io_r2c;
    s.v_io_tmp = hr_row_dx ? 0.0 : static_cast<double>(Hs * Ws * 4);
    s.v_spec = static_cast<double>(Hs * pitch * spec_elem);
    s.v_scale_row = (scaled && !nearest) ? static_cast<double>(Hs * 4) : 0.0;
    s.v_scale_col = scaled ? static_cast<double>(hr_half * 4) : 0.0;
    s.v_lr_io = static_cast<double>(H * W * io_bytes);
    s.v_lr_f32 = static_cast<double>(H * W * 4);
    s.v_fy = static_cast<double>(H * lr_half * 8);
    s.v_taps_total = static_cast<double>(C * hr_half * kh * 8 + Hs * 8 + (nearest ? hr_half * 8 : 0));
    s.taps_per_plane = static_cast<double>(hr_half * kh * 8 + (nearest ? hr_half * 8 : 0));

    s.spec_bytes_i64 = Hs * pitch * spec_elem;
    const int64_t scale_bytes = scaled ? ((nearest ? 0 : Hs) + hr_half) * 4 : 0;
    const int64_t lr_bytes = H * lr_half * 8 + H * W * 4;
    const int64_t io_hr_tmp = hr_row_dx ? 0 : Hs * Ws * 4;
    s.plane_bytes_i64 = s.spec_bytes_i64 + scale_bytes + lr_bytes + io_hr_tmp;
    s.io_plane_bytes_i64 = (H * W + (nearest ? 1 : 2) * Hs * Ws) * io_bytes;

    const bool pow2_lr = (H * W > 0) && (((H * W) & (H * W - 1)) == 0);
    s.lr_fft_flops_per_plane =
        static_cast<double>(H) * r2c_fft_flops(W) + static_cast<double>(lr_half) * c2c_fft_flops(H);
    s.cufft_eff_lr = pow2_lr ? 0.70 : 0.55;
    s.lr_launches = (H <= 32 && W <= 32) ? 1.0 : 2.0;

    const int64_t rows_per_blk = occ_c2r.rows_or_cols > 0
        ? static_cast<int64_t>(occ_c2r.rows_or_cols)
        : (Ws >= 512 ? 4 : (Ws >= 256 ? 8 : 16));
    s.row_ctas_per_plane = ceil_div_i64(Hs, rows_per_blk);
    const double rows_per_cta = static_cast<double>(Hs) / static_cast<double>(std::max<int64_t>(1, s.row_ctas_per_plane));
    s.col_groups = std::max<int64_t>(1, alias_groups);
    const double f_cols = static_cast<double>(
        occ_col.rows_or_cols > 0 ? occ_col.rows_or_cols : static_cast<int>(scale * 4));
    const double g_lanes = std::max(1.0, f_cols / static_cast<double>(scale));
    const bool factorized = is_factorized_height(Hs);

    s.occ_r2c = occ_r2c;
    s.r2c_cta_flops = rows_per_cta * (
        r2c_fft_flops(Ws) + (scaled ? static_cast<double>(hr_half) * scaled_pack_flops(occ_r2c.uses_tma) : 0.0));
    s.r2c_cta_smem = rows_per_cta * static_cast<double>(Ws) * 8.0 +
                     (scaled ? rows_per_cta * static_cast<double>(hr_half) * 4.0 : 0.0);
    s.r2c_barriers = scaled ? (occ_r2c.uses_tma ? 3.0 : 5.0) : 2.0;

    s.occ_c2r = occ_c2r;
    s.c2r_cta_flops = rows_per_cta * (
        r2c_fft_flops(Ws) + (scaled ? static_cast<double>(hr_half) * scaled_unpack_flops(occ_c2r.uses_tma) : 0.0));
    s.c2r_cta_smem = s.r2c_cta_smem;
    s.c2r_barriers = scaled ? (occ_c2r.uses_tma ? 3.0 : 5.0) : 2.0;

    // Alias column kernels share symmetric global tile transfers (both TMA on
    // sm_90+ !nearest, both scalar strided loops otherwise).
    const double n_col_ffts = nearest ? 1.0 : 2.0;
    const double col_fft_base = n_col_ffts * c2c_fft_flops(Hs) * (factorized ? 1.35 : 1.0);
    const double solve_per_bin = 4.0 * static_cast<double>(kh) + (nearest ? 42.0 : 28.0);
    const double pack_per_bin = scaled
        ? (nearest ? scaled_pack_flops(true) : (scaled_pack_flops(true) + scaled_unpack_flops(true)))
        : 0.0;
    s.occ_col = occ_col;
    s.col_cta_flops = f_cols * (col_fft_base + static_cast<double>(Hs) * (solve_per_bin + pack_per_bin));
    s.col_cta_smem = (nearest ? 1.0 : 2.0) * static_cast<double>(Hs) * f_cols * static_cast<double>(spec_elem) +
                     n_col_ffts * static_cast<double>(Hs) * f_cols * (factorized ? 16.0 : 10.0) +
                     2.0 * static_cast<double>(H) * g_lanes * 8.0 +
                     2.0 * static_cast<double>(H) * f_cols * 12.0 +
                     (scaled ? (static_cast<double>(nearest ? 0 : Hs) + static_cast<double>(Hs)) * 4.0 : 0.0);
    s.col_barriers = nearest
        ? ((scaled ? 7.0 : 5.0) + (factorized ? 4.0 : 0.0))
        : (7.0 + (factorized ? 8.0 : 0.0));
    return s;
}

S1Plan to_s1_plan(S1Path path, const ThreePassBest &b) {
    return S1Plan{path, b.chunk, b.use_persist, b.window_bytes, b.pred_us};
}

AliasPlan to_alias_plan(AliasPath path, const ThreePassBest &b) {
    return AliasPlan{path, b.chunk, b.use_persist, b.window_bytes, b.pred_us};
}

// -----------------------------------------------------------------------------
// Solvers: s=1 unpadded, s=1 padded, s=2/3 alias
// -----------------------------------------------------------------------------
S1Plan solve_unpadded(const S1Problem &prob, const runtime::HardwareProfile &hw,
                      const HwRates &rates) {
    const int64_t H = prob.H0, W = prob.W0;
    const int64_t planes = prob.B * prob.C;
    const int64_t io_bytes = mixed_elem_bytes(prob.dtype);
    const int64_t pitch = ff::pitch(W);
    const int64_t col_groups = ff::column_groups(H, W);
    const bool use_pdl = prob.row_dx_ready && row_tma::pdl_enabled(prob.dev);

    auto fits = [&](int64_t smem) { return smem > 0 && (hw.max_smem <= 0 || smem <= hw.max_smem); };
    const bool allow_scaled = prob.scaled_mode != ScaledSpectrumMode::Off && prob.use_taps && prob.safe_lambda;
    const bool has_zsplit = fits(ff::fused_mixed_smem(H, W, prob.use_taps)) && prob.aligned_out8;
    const bool has_fused_gen = prob.use_taps && fits(ff::fused_gen_smem(H, W));
    const bool has_loop_half = allow_scaled && fits(ff::loop_half_smem(H, W));
    const bool has_col_float = col_groups > 0 && fits(ff::column_smem(H, prob.use_taps));
    const bool has_col_half = allow_scaled && prob.row_dx_ready && col_groups > 0 && fits(ff::column_half_smem(H));

    auto eval_loop_half = [&]() {
        const auto occ = resolve_stage_occ(hw, ff::loop_half_stage_attrs(H, W), 1, 4);
        const double us = predict_single_pass_us(
            S1Path::LoopHalf, false, H, W, H, W, planes, prob.C, prob.kh, io_bytes, false, occ, rates);
        return S1Plan{S1Path::LoopHalf, planes, false, 0, us};
    };
    auto eval_col_half = [&]() {
        const auto r2c_a = row_tma::stage_attrs(prob.dev, H, W, prob.dtype, true, false);
        const auto c2r_a = row_tma::stage_attrs(prob.dev, H, W, prob.dtype, true, true);
        const auto col_a = ff::column_half_stage_attrs(prob.dev, H, prob.kh);
        const auto spec = build_s1_three_pass_spec(
            true, false, true, H, W, H, W, planes, prob.C, prob.kh, io_bytes, pitch, col_groups,
            resolve_stage_occ(hw, r2c_a, 2, 8),
            resolve_stage_occ(hw, col_a, 1, 8),
            resolve_stage_occ(hw, c2r_a, 2, 8));
        return to_s1_plan(S1Path::ColHalf, optimize_three_pass(spec, hw, rates));
    };

    if (prob.scaled_mode == ScaledSpectrumMode::Force && prob.safe_lambda && (has_loop_half || has_col_half)) {
        if (has_loop_half) {
            bool loop_preferred = !has_fused_gen;
            if (has_fused_gen) {
                const auto ga = ff::fused_gen_mixed_stage_attrs(H, W, prob.dtype, prob.kh, prob.batch_kernels);
                const auto la = ff::loop_half_stage_attrs(H, W);
                loop_preferred = compute_active_blocks_per_sm(hw, la) > compute_active_blocks_per_sm(hw, ga);
            }
            if (loop_preferred)
                return eval_loop_half();
        }
        if (has_col_half)
            return eval_col_half();
    }

    S1Plan best{S1Path::Fallback, planes, false, 0,
                prob.allow_fallback ? predict_fallback_folded_us(H, W, planes, prob.C, io_bytes, rates)
                                    : std::numeric_limits<double>::infinity()};
    auto consider = [&](const S1Plan &cand) {
        if (cand.pred_us < best.pred_us)
            best = cand;
    };

    if (has_zsplit) {
        const auto a = ff::fused_mixed_stage_attrs(H, W, prob.dtype, prob.use_taps, prob.kh, prob.batch_kernels);
        const double us = predict_single_pass_us(
            S1Path::ZSplit, false, H, W, H, W, planes, prob.C, prob.kh, io_bytes,
            !prob.aligned_x8, resolve_stage_occ(hw, a, 1, 16), rates);
        consider(S1Plan{S1Path::ZSplit, planes, false, 0, us});
    }
    if (has_fused_gen) {
        const auto a = ff::fused_gen_mixed_stage_attrs(H, W, prob.dtype, prob.kh, prob.batch_kernels);
        const double us = predict_single_pass_us(
            S1Path::FusedGen, false, H, W, H, W, planes, prob.C, prob.kh, io_bytes,
            false, resolve_stage_occ(hw, a, 1, 8), rates);
        consider(S1Plan{S1Path::FusedGen, planes, false, 0, us});
    }
    if (has_loop_half)
        consider(eval_loop_half());
    if (has_col_float) {
        const auto r2c_a = prob.row_dx_ready ? row_tma::stage_attrs(prob.dev, H, W, prob.dtype, false, false) : KernelStageAttrs{};
        const auto c2r_a = prob.row_dx_ready ? row_tma::stage_attrs(prob.dev, H, W, prob.dtype, false, true) : KernelStageAttrs{};
        const auto col_a = ff::column_stage_attrs(prob.dev, H, prob.use_taps, prob.kh, prob.batch_kernels, use_pdl);
        const auto spec = build_s1_three_pass_spec(
            false, false, prob.row_dx_ready, H, W, H, W, planes, prob.C, prob.kh, io_bytes, pitch, col_groups,
            resolve_stage_occ(hw, r2c_a, 2, 8),
            resolve_stage_occ(hw, col_a, 2, 8),
            resolve_stage_occ(hw, c2r_a, 2, 8));
        consider(to_s1_plan(S1Path::ColFloat, optimize_three_pass(spec, hw, rates)));
    }
    if (has_col_half)
        consider(eval_col_half());
    return best;
}

S1Plan solve_padded(const S1Problem &prob, const runtime::HardwareProfile &hw,
                    const HwRates &rates) {
    const int64_t H0 = prob.H0, W0 = prob.W0;
    const int64_t H = H0 + 2 * prob.pad, W = W0 + 2 * prob.pad;
    const int64_t planes = prob.B * prob.C;
    const int64_t io_bytes = mixed_elem_bytes(prob.dtype);
    const int64_t pitch = ff::pitch(W);

    auto fits = [&](int64_t smem) { return smem > 0 && (hw.max_smem <= 0 || smem <= hw.max_smem); };
    const bool allow_scaled = prob.scaled_mode != ScaledSpectrumMode::Off && prob.safe_lambda;
    const bool has_zsplit = fits(ff::fused_mixed_smem(H, W, true));
    const bool has_loop_half = allow_scaled && fits(ff::loop_half_smem(H, W));
    const bool has_col_float = ff::padded_column_float_supported(H, W);
    const bool has_col_half = allow_scaled && fits(ff::padded_column_half_smem(H, W));

    auto eval_loop_half = [&]() {
        const auto occ = resolve_stage_occ(hw, ff::loop_half_stage_attrs(H, W), 1, 4);
        const double us = predict_single_pass_us(
            S1Path::LoopHalf, true, H0, W0, H, W, planes, prob.C, prob.kh, io_bytes, false, occ, rates);
        return S1Plan{S1Path::LoopHalf, planes, false, 0, us};
    };
    auto eval_padded_col = [&](bool scaled) {
        const auto ps = ff::padded_column_stage_attrs(H, W, scaled);
        const auto spec = build_s1_three_pass_spec(
            scaled, true, true, H0, W0, H, W, planes, prob.C, prob.kh, io_bytes, pitch, ps.col_groups,
            resolve_stage_occ(hw, ps.row_r2c, 2, 8),
            resolve_stage_occ(hw, ps.col, scaled ? 1 : 2, 8),
            resolve_stage_occ(hw, ps.row_c2r, 2, 8));
        return to_s1_plan(scaled ? S1Path::ColHalf : S1Path::ColFloat, optimize_three_pass(spec, hw, rates));
    };

    if (prob.scaled_mode == ScaledSpectrumMode::Force && prob.safe_lambda && !has_zsplit) {
        if (has_loop_half)
            return eval_loop_half();
        if (has_col_half)
            return eval_padded_col(true);
    }

    S1Plan best{S1Path::Fallback, planes, false, 0, std::numeric_limits<double>::infinity()};
    if (prob.allow_fallback) {
        S1Problem inner = prob;
        inner.H0 = H;
        inner.W0 = W;
        inner.pad = 0;
        inner.aligned_x8 = true;
        inner.aligned_out8 = true;
        inner.row_dx_ready = row_tma::supported(prob.dev, H, W, prob.dtype, nullptr);
        const S1Plan inner_plan = solve_unpadded(inner, hw, rates);
        const double pad_in = static_cast<double>(planes * H0 * W0 * io_bytes);
        const double pad_out = static_cast<double>(planes * H * W * io_bytes);
        const double miss_pad = 1.0 - l2_hit_fraction(pad_out, pad_in, false, rates);
        const double t_pad = mem_stage_us(pad_in + miss_pad * pad_out, pad_in + pad_out, 0.0, rates, 3.0);
        const double t_crop = mem_stage_us(miss_pad * pad_out + pad_in, pad_out + pad_in, 0.0, rates, 1.0);
        best.pred_us = t_pad + inner_plan.pred_us + t_crop;
    }

    auto consider = [&](const S1Plan &cand) {
        if (cand.pred_us < best.pred_us)
            best = cand;
    };
    if (has_zsplit) {
        const auto a = ff::fused_mixed_stage_attrs(H, W, prob.dtype, true, prob.kh, prob.batch_kernels);
        const double us = predict_single_pass_us(
            S1Path::ZSplit, true, H0, W0, H, W, planes, prob.C, prob.kh, io_bytes,
            false, resolve_stage_occ(hw, a, 1, 16), rates);
        consider(S1Plan{S1Path::ZSplit, planes, false, 0, us});
    }
    if (has_loop_half)
        consider(eval_loop_half());
    if (has_col_float)
        consider(eval_padded_col(false));
    if (has_col_half)
        consider(eval_padded_col(true));
    return best;
}

AliasPlan solve_alias_mixed(const AliasProblem &prob, const runtime::HardwareProfile &hw,
                            const HwRates &rates) {
    const int64_t H = prob.H, W = prob.W, scale = prob.scale;
    const int64_t Hs = H * scale, Ws = W * scale;
    const int64_t planes = prob.B * prob.C;
    const int64_t io_bytes = mixed_elem_bytes(prob.dtype);
    const int64_t pitch = ff::pitch(Ws);
    const int64_t groups = ff::alias_groups(Hs, Ws, scale, prob.nearest);
    const bool use_pdl_f = !prob.nearest && prob.hr_row_dx && row_tma::pdl_enabled(prob.dev);

    auto fits = [&](int64_t smem) { return smem > 0 && (hw.max_smem <= 0 || smem <= hw.max_smem); };
    const bool has_col_float = groups > 0 && fits(ff::alias_smem(Hs, Ws, scale, prob.nearest));
    const bool has_col_half = prob.scaled_mode != ScaledSpectrumMode::Off &&
                              prob.safe_lambda && prob.hr_row_dx && groups > 0 &&
                              fits(ff::alias_column_half_smem(Hs, Ws, scale, prob.nearest));
    if (!has_col_float && !has_col_half)
        return AliasPlan{AliasPath::Fallback, planes, false, 0, 0.0};

    auto eval_col = [&](bool scaled) -> AliasPlan {
        const bool row_dx = scaled ? true : prob.hr_row_dx;
        const auto r2c_a = (!prob.nearest && row_dx)
            ? row_tma::stage_attrs(prob.dev, Hs, Ws, prob.dtype, scaled, false)
            : KernelStageAttrs{};
        const auto c2r_a = row_dx
            ? row_tma::stage_attrs(prob.dev, Hs, Ws, prob.dtype, scaled, true)
            : KernelStageAttrs{};
        const auto col_a = scaled
            ? ff::alias_column_half_stage_attrs(prob.dev, Hs, W, scale, prob.nearest, prob.kh)
            : ff::alias_column_stage_attrs(prob.dev, Hs, W, scale, prob.nearest, prob.kh, use_pdl_f);
        const auto spec = build_alias_three_pass_spec(
            scaled, prob.nearest, row_dx, H, W, scale, planes, prob.C, prob.kh, io_bytes, pitch, groups,
            resolve_stage_occ(hw, r2c_a, 2, 8),
            resolve_stage_occ(hw, col_a, scaled ? 1 : 2, 8),
            resolve_stage_occ(hw, c2r_a, 2, 8));
        return to_alias_plan(scaled ? AliasPath::ColHalf : AliasPath::ColFloat,
                             optimize_three_pass(spec, hw, rates));
    };

    if (prob.scaled_mode == ScaledSpectrumMode::Force && prob.safe_lambda && has_col_half)
        return eval_col(true);

    AliasPlan best{AliasPath::Fallback, planes, false, 0, std::numeric_limits<double>::infinity()};
    if (has_col_float)
        best = eval_col(false);
    if (has_col_half) {
        const AliasPlan cand = eval_col(true);
        if (cand.pred_us < best.pred_us)
            best = cand;
    }
    return best;
}

// -----------------------------------------------------------------------------
// Unified strict-FP32 nearest-prior solver: compares HR fixed_filter_alias_nearest
// against low-resolution Polyphase Form 1 Hot and Form 2b Cold on identical HwRates.
// -----------------------------------------------------------------------------
NearestFp32Plan eval_poly_form1_hot(const NearestFp32Problem &prob,
                                    const polyphase_detail::PolyStageAttrs &pa,
                                    const runtime::HardwareProfile &hw,
                                    const HwRates &rates) {
    const int64_t H = prob.H, W = prob.W, s = prob.scale;
    const int64_t WH = W / 2 + 1;
    const int64_t planes = prob.B * prob.C;
    const int64_t s2 = s * s;

    const auto occ_r2c = resolve_stage_occ(hw, pa.row_r2c, 4, 4);
    const auto occ_col = resolve_stage_occ(hw, pa.col_f1, 4, 4);
    const auto occ_c2r = resolve_stage_occ(hw, pa.row_c2r, 4, 4);
    const auto occ_sr  = resolve_stage_occ(hw, pa.spatial_recon, 4, 8);
    if (occ_r2c.r <= 0 || occ_col.r <= 0 || occ_c2r.r <= 0 || occ_sr.r <= 0)
        return NearestFp32Plan{NearestFp32Path::PolyForm1Hot, planes, false, 0,
                               std::numeric_limits<double>::infinity()};

    const int64_t row_f = std::max<int64_t>(1, occ_r2c.rows_or_cols > 0 ? occ_r2c.rows_or_cols : 8);
    const int64_t col_f = std::max<int64_t>(1, occ_col.rows_or_cols > 0 ? occ_col.rows_or_cols : 8);
    const int64_t col_groups = ceil_div_i64(WH, col_f);
    const bool factorized = is_factorized_height(H);

    const double v_y = static_cast<double>(H * W * 4);
    const double v_spec = static_cast<double>(H * WH * 8);
    const double v_z = static_cast<double>(H * W * 4);
    const double v_out = static_cast<double>((H * s) * (W * s) * 4);
    const double v_g_tot = static_cast<double>(prob.C * H * WH * 8);
    const double w_inter = v_spec + v_z;
    const double w_io = v_y + v_out;
    // Inter-call L2 survival of cached G accounts for full-call I/O eviction.
    const double h_g = l2_hit_fraction(v_g_tot, static_cast<double>(planes) * w_io, false, rates);

    const int64_t plane_bytes_i64 = H * WH * 8 + H * W * 4;
    const int64_t io_bytes_i64 = (H * W + (H * s) * (W * s)) * 4;
    const auto chunks = candidate_chunks(
        planes, plane_bytes_i64, plane_bytes_i64, io_bytes_i64,
        col_groups, hw.sm_count, occ_col.r, hw, /*allow_persist=*/false);

    // Power-of-2 row widths use real_mode::folded (W/2 C2C FFT); non-pow2 use real_mode::normal.
    const bool row_folded = (W > 0) && ((W & (W - 1)) == 0);
    const double row_cta_flops = static_cast<double>(row_f) * (row_folded ? r2c_fft_flops(W) : c2c_fft_flops(W));
    const double row_cta_smem = static_cast<double>(row_f) * static_cast<double>(W) * (row_folded ? 8.0 : 16.0);
    const double col_cta_flops = static_cast<double>(col_f) * (
        2.0 * c2c_fft_flops(H) * (factorized ? 1.35 : 1.0) + static_cast<double>(H) * 8.0);
    const double col_cta_smem = static_cast<double>(H) * static_cast<double>(col_f) *
                                (factorized ? 64.0 : 52.0);
    const double col_bars = 5.0 + (factorized ? 8.0 : 0.0);
    const int64_t sr_tiles_pp = ceil_div_i64(W, 32) * ceil_div_i64(H, 8);
    const int64_t total_taps = (s == 2) ? 49 : ((s == 3) ? 81 : 64);
    const int64_t z_loads = (s == 2) ? 16 : ((s == 3) ? 9 : 4);
    const int64_t zh_zw = (s == 4) ? (9 * 33) : (11 * 35);
    const double sr_cta_flops = 256.0 * (2.0 * static_cast<double>(total_taps) + 16.0);
    const double sr_cta_smem =
        256.0 * static_cast<double>(z_loads + total_taps) * 4.0 +
        static_cast<double>(zh_zw) * 4.0 +
        ((s == 3) ? (2.0 * 256.0 * 3.0 * 4.0) : 0.0);
    const double sr_bars = (s == 3) ? 4.0 : 1.0;

    NearestFp32Plan best{NearestFp32Path::PolyForm1Hot, planes, false, 0,
                         std::numeric_limits<double>::infinity()};
    for (int64_t ch : chunks) {
        double tot = 0.0;
        const double halo_z = static_cast<double>(zh_zw) / 256.0;
        for (int64_t off = 0; off < planes; off += ch) {
            const int64_t cj_i = std::min(ch, planes - off);
            const double cj = static_cast<double>(cj_i);
            const double g_l2 = std::min(v_g_tot, cj * v_spec);
            const double miss = 1.0 - l2_hit_fraction(cj * w_inter + g_l2, cj * w_io, false, rates);
            const int64_t new_g = std::max<int64_t>(0, std::min(off + cj_i, prob.C) - off);
            const int64_t reuse_g = cj_i - new_g;
            const double g_dr = std::min(
                g_l2,
                static_cast<double>(new_g) * v_spec * (1.0 - h_g) +
                static_cast<double>(reuse_g) * v_spec * miss);

            const double t1_c = wave_compute_us(
                ceil_div_i64(cj_i * H, row_f), occ_r2c.r, occ_r2c.warps,
                row_cta_flops, row_cta_smem, 2.0, rates);
            tot += mem_stage_us(cj * (v_y + miss * v_spec), cj * (v_y + v_spec), t1_c, rates);

            const double t2_c = wave_compute_us(
                cj_i * col_groups, occ_col.r, occ_col.warps,
                col_cta_flops, col_cta_smem, col_bars, rates);
            tot += mem_stage_us(cj * miss * 2.0 * v_spec + g_dr, cj * 2.0 * v_spec + g_l2, t2_c, rates);

            const double t3_c = wave_compute_us(
                ceil_div_i64(cj_i * H, row_f), occ_c2r.r, occ_c2r.warps,
                row_cta_flops, row_cta_smem, 2.0, rates);
            tot += mem_stage_us(cj * miss * (v_spec + v_z), cj * (v_spec + v_z), t3_c, rates);

            // Stage 4 is a barrier-separated 2D stencil (halo loads -> __syncthreads() ->
            // SMEM/FMA stencil -> HR writes), so memory & compute partially serialize (smooth hypot roofline).
            const double miss_y_sr =
                1.0 - l2_hit_fraction(cj * (v_y + v_spec + v_z) + g_l2, cj * v_out, false, rates);
            const double t4_c = wave_compute_us(
                cj_i * sr_tiles_pp, occ_sr.r, occ_sr.warps,
                sr_cta_flops, sr_cta_smem, sr_bars, rates);
            const double d4_us = (cj * (v_out + miss * halo_z * v_z + miss_y_sr * v_y)) / rates.b_dram_bp_us;
            const double l4_us = (cj * (v_out + halo_z * v_z + v_y)) / rates.b_l2_bp_us;
            tot += kLaunchUs + std::hypot(std::max(d4_us, l4_us), t4_c);
        }
        if (tot < best.pred_us) {
            best.chunk = ch;
            best.pred_us = tot;
        }
    }
    return best;
}

NearestFp32Plan eval_poly_form2b_cold(const NearestFp32Problem &prob,
                                      const polyphase_detail::PolyStageAttrs &pa,
                                      const runtime::HardwareProfile &hw,
                                      const HwRates &rates) {
    const int64_t H = prob.H, W = prob.W, s = prob.scale;
    const int64_t WH = W / 2 + 1;
    const int64_t planes = prob.B * prob.C;
    const int64_t s2 = s * s;

    const auto occ_r2c = resolve_stage_occ(hw, pa.row_r2c, 4, 4);
    const auto occ_col = resolve_stage_occ(hw, pa.col_f2b, 3, 4);
    const auto occ_c2r = resolve_stage_occ(hw, pa.row_c2r_f2b, 4, 4);
    if (occ_r2c.r <= 0 || occ_col.r <= 0 || occ_c2r.r <= 0)
        return NearestFp32Plan{NearestFp32Path::PolyForm2bCold, planes, false, 0,
                               std::numeric_limits<double>::infinity()};

    const int64_t row_f = std::max<int64_t>(1, occ_r2c.rows_or_cols > 0 ? occ_r2c.rows_or_cols : 8);
    const int64_t col_f = std::max<int64_t>(1, occ_col.rows_or_cols > 0 ? occ_col.rows_or_cols : 8);
    const int64_t col_groups = ceil_div_i64(WH, col_f);
    const bool factorized = is_factorized_height(H);

    const double v_y = static_cast<double>(H * W * 4);
    const double v_in = static_cast<double>(H * WH * 8);
    const double v_ph = static_cast<double>(H * s2 * WH * 8);
    const double v_out = static_cast<double>((H * s) * (W * s) * 4);
    const double w_inter = v_in + v_ph;
    const double w_io = v_y + v_out;

    const int64_t plane_bytes_i64 = H * WH * 8 * (1 + s2);
    const int64_t io_bytes_i64 = (H * W + (H * s) * (W * s)) * 4;
    const auto chunks = candidate_chunks(
        planes, plane_bytes_i64, plane_bytes_i64, io_bytes_i64,
        col_groups, hw.sm_count, occ_col.r, hw, /*allow_persist=*/false);

    const bool row_folded = (W > 0) && ((W & (W - 1)) == 0);
    const double r2c_cta_flops = static_cast<double>(row_f) * (row_folded ? r2c_fft_flops(W) : c2c_fft_flops(W));
    const double r2c_cta_smem = static_cast<double>(row_f) * static_cast<double>(W) * (row_folded ? 8.0 : 16.0);
    const double col_fft_flops = static_cast<double>(1 + s2) * c2c_fft_flops(H) * (factorized ? 1.35 : 1.0);
    const double dft_flops =
        static_cast<double>(H) * (static_cast<double>(s2) * 20.0 + 90.0) +
        static_cast<double>(s2 * prob.kh * prob.kw) * 16.0;
    const double col_cta_flops = static_cast<double>(col_f) * (col_fft_flops + dft_flops);
    const double col_cta_smem =
        static_cast<double>(1 + s2) * static_cast<double>(H) * static_cast<double>(col_f) *
            (factorized ? 32.0 : 26.0) +
        static_cast<double>(H) * static_cast<double>(col_f) * 24.0;
    const double col_bars = 3.0 + 3.0 * static_cast<double>(s2) +
                            (factorized ? 4.0 * static_cast<double>(1 + s2) : 0.0);
    const double c2r_cta_flops = static_cast<double>(s) * (c2c_fft_flops(W) + static_cast<double>(W));
    const double c2r_cta_smem = static_cast<double>(s) * static_cast<double>(W) * 20.0;

    NearestFp32Plan best{NearestFp32Path::PolyForm2bCold, planes, false, 0,
                         std::numeric_limits<double>::infinity()};
    for (int64_t ch : chunks) {
        double tot = 0.0;
        for (int64_t off = 0; off < planes; off += ch) {
            const int64_t cj_i = std::min(ch, planes - off);
            const double cj = static_cast<double>(cj_i);
            const double miss = 1.0 - l2_hit_fraction(cj * w_inter, cj * w_io, false, rates);

            const double t1_c = wave_compute_us(
                ceil_div_i64(cj_i * H, row_f), occ_r2c.r, occ_r2c.warps,
                r2c_cta_flops, r2c_cta_smem, 2.0, rates);
            tot += mem_stage_us(cj * (v_y + miss * v_in), cj * (v_y + v_in), t1_c, rates);

            const double t2_c = wave_compute_us(
                cj_i * col_groups, occ_col.r, occ_col.warps,
                col_cta_flops, col_cta_smem, col_bars, rates);
            tot += mem_stage_us(cj * miss * (v_in + v_ph), cj * (v_in + v_ph), t2_c, rates);

            const double t3_c = wave_compute_us(
                cj_i * H * s, occ_c2r.r, occ_c2r.warps,
                c2r_cta_flops, c2r_cta_smem, 3.0, rates);
            tot += mem_stage_us(cj * (v_out + miss * (v_ph + v_y)), cj * (v_out + v_ph + v_y), t3_c, rates);
        }
        if (tot < best.pred_us) {
            best.chunk = ch;
            best.pred_us = tot;
        }
    }
    return best;
}

NearestFp32Plan solve_nearest_fp32(const NearestFp32Problem &prob,
                                   const runtime::HardwareProfile &hw,
                                   const HwRates &rates) {
    const auto pa = polyphase_detail::query_stage_attrs(
        static_cast<int>(prob.H), static_cast<int>(prob.W), static_cast<int>(prob.scale));
    NearestFp32Plan best = eval_poly_form2b_cold(prob, pa, hw, rates);

    if (prob.form1_eligible) {
        const NearestFp32Plan f1 = eval_poly_form1_hot(prob, pa, hw, rates);
        if (f1.pred_us < best.pred_us)
            best = f1;
    }

    if (prob.alias_eligible) {
        const int64_t Hs = prob.H * prob.scale, Ws = prob.W * prob.scale;
        const int64_t groups = ff::alias_groups(Hs, Ws, prob.scale, /*nearest=*/true);
        const int64_t smem = ff::alias_smem(Hs, Ws, prob.scale, /*nearest=*/true);
        if (groups > 0 && smem > 0 && (hw.max_smem <= 0 || smem <= hw.max_smem)) {
            const auto c2r_a = prob.hr_row_dx
                ? row_tma::stage_attrs(prob.dev, Hs, Ws, MixedDtype::Float32, false, true)
                : KernelStageAttrs{};
            const auto col_a = ff::alias_column_stage_attrs(
                prob.dev, Hs, prob.W, prob.scale, /*nearest=*/true, prob.kh, /*use_pdl=*/false);
            ThreePassSpec spec = build_alias_three_pass_spec(
                /*scaled=*/false, /*nearest=*/true, prob.hr_row_dx,
                prob.H, prob.W, prob.scale, prob.B * prob.C, prob.C, prob.kh, /*io_bytes=*/4,
                ff::pitch(Ws), groups,
                resolve_stage_occ(hw, KernelStageAttrs{}, 2, 8),
                resolve_stage_occ(hw, col_a, 2, 8),
                resolve_stage_occ(hw, c2r_a, 2, 8));
            // Strict FP32 LR input needs no FP16->FP32 cast before cuFFT; nearest
            // column solve has no explicit-prior alias-coupling SMEM read and runs
            // straight-line tap FMAs at ~2x FFT-shuffle issue efficiency.
            spec.v_lr_f32 = 0.0;
            spec.plane_bytes_i64 -= prob.H * prob.W * 4;
            const double f_cols = static_cast<double>(
                spec.occ_col.rows_or_cols > 0 ? spec.occ_col.rows_or_cols
                                              : static_cast<int>(prob.scale * 4));
            spec.col_cta_smem = std::max(0.0, spec.col_cta_smem - 2.0 * static_cast<double>(prob.H) * f_cols * 12.0);
            const double solve_per_bin = 4.0 * static_cast<double>(prob.kh) + 42.0;
            spec.col_cta_flops = std::max(0.0, spec.col_cta_flops - 0.5 * f_cols * static_cast<double>(Hs) * solve_per_bin);
            const ThreePassBest ab = optimize_three_pass(spec, hw, rates);
            if (ab.pred_us < best.pred_us) {
                best = NearestFp32Plan{
                    NearestFp32Path::AliasNearest, ab.chunk, ab.use_persist, ab.window_bytes, ab.pred_us};
            }
        }
    }
    return best;
}

// -----------------------------------------------------------------------------
// Unified O(1) host-side decision cache
// -----------------------------------------------------------------------------
uint32_t current_env_signature() {
    uint32_t sig = 0;
    const char *tma = std::getenv("CONVERSE2D_TMA");
    if (tma && tma[0] == '0' && tma[1] == '\0')
        sig |= 1u << 0;
    const char *row = std::getenv("CONVERSE2D_ROW_CUFFTDX");
    if (row && *row) {
        if (std::strcmp(row, "0") == 0) sig |= 1u << 1;
        else if (std::strcmp(row, "portable") == 0) sig |= 1u << 2;
        else if (std::strcmp(row, "force") == 0) sig |= 1u << 3;
    }
    const char *p2 = std::getenv("CONVERSE2D_TMA_PIPE2");
    if (p2 && *p2) {
        if (std::strcmp(p2, "0") == 0) sig |= 1u << 4;
        else if (std::strcmp(p2, "force") == 0) sig |= 1u << 5;
    }
    return sig;
}

struct PlanCacheKey {
    int dev;
    int64_t planes, C, H0, W0, aux;
    int kh, dtype;
    uint32_t flags, env_sig;

    bool operator==(const PlanCacheKey &o) const {
        return dev == o.dev && planes == o.planes && C == o.C &&
               H0 == o.H0 && W0 == o.W0 && aux == o.aux &&
               kh == o.kh && dtype == o.dtype &&
               flags == o.flags && env_sig == o.env_sig;
    }
};

struct PlanCacheKeyHash {
    size_t operator()(const PlanCacheKey &k) const noexcept {
        size_t h = static_cast<size_t>(k.dev);
        auto mix = [&](uint64_t v) {
            h ^= static_cast<size_t>(v) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        };
        mix(static_cast<uint64_t>(k.planes));
        mix(static_cast<uint64_t>(k.C));
        mix(static_cast<uint64_t>(k.H0));
        mix(static_cast<uint64_t>(k.W0));
        mix(static_cast<uint64_t>(k.aux));
        mix(static_cast<uint64_t>(k.kh));
        mix(static_cast<uint64_t>(k.dtype));
        mix(static_cast<uint64_t>(k.flags));
        mix(static_cast<uint64_t>(k.env_sig));
        return h;
    }
};

std::mutex g_plan_cache_mutex;

template <typename PlanT>
std::unordered_map<PlanCacheKey, PlanT, PlanCacheKeyHash> &plan_cache() {
    static auto *m = new std::unordered_map<PlanCacheKey, PlanT, PlanCacheKeyHash>();
    return *m;
}

template <typename PlanT, typename SolverFn>
PlanT cached_plan(const PlanCacheKey &key, bool capturing, SolverFn &&solve) {
    PlanT plan{};
    bool hit = false;
    {
        std::lock_guard<std::mutex> lock(g_plan_cache_mutex);
        const auto &m = plan_cache<PlanT>();
        auto it = m.find(key);
        if (it != m.end()) {
            plan = it->second;
            hit = true;
        }
    }
    if (!hit) {
        plan = solve();
        std::lock_guard<std::mutex> lock(g_plan_cache_mutex);
        auto &m = plan_cache<PlanT>();
        if (m.size() >= kMaxPlanCacheEntries)
            m.clear();
        m.emplace(key, plan);
    }
    if (capturing) {
        plan.use_persist = false;
        plan.window_bytes = 0;
    }
    return plan;
}

} // namespace

const char *s1_path_name(S1Path path) {
    switch (path) {
    case S1Path::ZSplit:   return "zsplit";
    case S1Path::FusedGen: return "fused_gen";
    case S1Path::LoopHalf: return "loop_half";
    case S1Path::ColFloat: return "col_float";
    case S1Path::ColHalf:  return "col_half";
    default:               return "fallback";
    }
}

const char *alias_path_name(AliasPath path) {
    switch (path) {
    case AliasPath::ColFloat: return "alias_col_float";
    case AliasPath::ColHalf:  return "alias_col_half";
    default:                  return "fallback";
    }
}

const char *nearest_fp32_path_name(NearestFp32Path path) {
    switch (path) {
    case NearestFp32Path::AliasNearest:   return "alias_nearest";
    case NearestFp32Path::PolyForm1Hot:   return "poly_form1_hot";
    case NearestFp32Path::PolyForm2bCold: return "poly_form2b_cold";
    default:                              return "unknown";
    }
}

int compute_active_blocks_per_sm(const runtime::HardwareProfile &hw,
                                 const KernelStageAttrs &attrs) {
    const int threads = attrs.threads;
    const int regs = attrs.num_regs;
    const int dyn_smem = attrs.dynamic_smem;
    const int stat_smem = attrs.static_smem;
    if (threads <= 0 || threads > hw.max_threads_per_block ||
        regs < 0 || regs > 255 || dyn_smem < 0 || stat_smem < 0 ||
        (hw.max_smem > 0 && dyn_smem + stat_smem > hw.max_smem))
        return 0;

    const int warp_size = hw.warp_size > 0 ? hw.warp_size : 32;
    const int warps = ceil_div_int(threads, warp_size);
    int limit = std::min(hw.max_blocks_per_sm > 0 ? hw.max_blocks_per_sm : 16,
                         hw.max_threads_per_sm > 0 ? (hw.max_threads_per_sm / (warps * warp_size)) : 16);

    const int granularity = (hw.cc / 10 == 7) ? 256 : 128;
    const int total_smem = dyn_smem + stat_smem + std::max(0, hw.reserved_smem_per_block);
    const int allocated = total_smem > 0 ? align_up_int(total_smem, granularity) : 0;
    if (allocated > 0 && hw.max_smem_per_sm > 0)
        limit = std::min(limit, hw.max_smem_per_sm / allocated);

    const int regs_per_warp = align_up_int(regs * warp_size, 256);
    if (regs_per_warp > 0 && hw.regs_per_sm > 0 && hw.regs_per_block > 0) {
        constexpr int kPartitions = 4;
        if (align_up_int(warps, kPartitions) * regs_per_warp > hw.regs_per_block)
            return 0;
        const int warps_per_part = (hw.regs_per_sm / kPartitions) / regs_per_warp;
        limit = std::min(limit, (warps_per_part * kPartitions) / warps);
    }
    return std::max(0, limit);
}

S1Plan plan_s1_mixed(const S1Problem &prob) {
    // Unified Eager/Graph (path, chunk) selection preserves bit-identical outputs
    // and prewarmed cuFFT plans; capturing only disables L2 persistence side effects.
    const uint32_t flags =
        (prob.use_taps ? 1u << 0 : 0u) |
        (prob.batch_kernels ? 1u << 1 : 0u) |
        (prob.aligned_x8 ? 1u << 2 : 0u) |
        (prob.aligned_out8 ? 1u << 3 : 0u) |
        (prob.row_dx_ready ? 1u << 4 : 0u) |
        (prob.safe_lambda ? 1u << 6 : 0u) |
        (prob.allow_fallback ? 1u << 7 : 0u) |
        (static_cast<uint32_t>(prob.scaled_mode) << 8);
    const uint32_t env_sig =
        (prob.pad == 0 && (prob.H0 >= 128 || prob.W0 >= 128)) ? current_env_signature() : 0u;
    const PlanCacheKey key{
        prob.dev, prob.B * prob.C, prob.C, prob.H0, prob.W0, prob.pad,
        prob.kh, static_cast<int>(prob.dtype), flags, env_sig};
    return cached_plan<S1Plan>(key, prob.capturing, [&]() {
        const runtime::HardwareProfile hw = runtime::query_hardware(prob.dev);
        const HwRates rates = resolve_hw_rates(hw);
        return prob.pad > 0 ? solve_padded(prob, hw, rates) : solve_unpadded(prob, hw, rates);
    });
}

AliasPlan plan_alias_mixed(const AliasProblem &prob) {
    const uint32_t flags =
        (prob.nearest ? 1u << 0 : 0u) |
        (prob.hr_row_dx ? 1u << 1 : 0u) |
        (prob.safe_lambda ? 1u << 2 : 0u) |
        (static_cast<uint32_t>(prob.scaled_mode) << 4);
    const PlanCacheKey key{
        prob.dev, prob.B * prob.C, prob.C, prob.H, prob.W, prob.scale,
        prob.kh, static_cast<int>(prob.dtype), flags, current_env_signature()};
    return cached_plan<AliasPlan>(key, prob.capturing, [&]() {
        const runtime::HardwareProfile hw = runtime::query_hardware(prob.dev);
        const HwRates rates = resolve_hw_rates(hw);
        return solve_alias_mixed(prob, hw, rates);
    });
}

NearestFp32Plan plan_nearest_fp32(const NearestFp32Problem &prob) {
    const uint32_t flags =
        (prob.alias_eligible ? 1u << 0 : 0u) |
        (prob.form1_eligible ? 1u << 1 : 0u) |
        (prob.hr_row_dx ? 1u << 2 : 0u) |
        (static_cast<uint32_t>(prob.kw) << 4);
    const PlanCacheKey key{
        prob.dev, prob.B * prob.C, prob.C, prob.H, prob.W, prob.scale,
        prob.kh, static_cast<int>(MixedDtype::Float32), flags, current_env_signature()};
    return cached_plan<NearestFp32Plan>(key, prob.capturing, [&]() {
        const runtime::HardwareProfile hw = runtime::query_hardware(prob.dev);
        const HwRates rates = resolve_hw_rates(hw);
        return solve_nearest_fp32(prob, hw, rates);
    });
}

void clear_plan_cache() {
    std::lock_guard<std::mutex> lock(g_plan_cache_mutex);
    plan_cache<S1Plan>().clear();
    plan_cache<AliasPlan>().clear();
    plan_cache<NearestFp32Plan>().clear();
}

#endif // CONVERSE2D_WITH_CUDA

} // namespace converse2d::inference
