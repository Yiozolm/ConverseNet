#include "s1_cost_model.h"

#include <cctype>
#include <cstdlib>
#include <string>

#ifdef CONVERSE2D_WITH_CUDA
#include "../core/cufftdx_row_tma.h"
#include "cufftdx_infer.h"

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

constexpr double kL2EffFrac = 0.72;
constexpr double kOccHalfWarps = 8.0;
constexpr double kAnalyticalDramEff = 0.80;
constexpr double kAnalyticalFftEff = 0.20;
constexpr double kLaunchEagerUs = 3.50;
constexpr double kLaunchGraphUs = 0.90;
constexpr double kPersistSetupUs = 3.0;
constexpr size_t kMaxPlanCacheEntries = 512;

struct HwRates {
    double sm = 1.0;
    double core_ghz = 1.0;
    double sm_fft_flops_per_us = 1.0;
    double sm_smem_bytes_per_us = 1.0;
    double b_dram_bp_us = 1.0;
    double b_l2_bp_us = 1.0;
    double l_eager_us = kLaunchEagerUs;
    double l_graph_us = kLaunchGraphUs;
    double l2_bytes = 0.0;
    double persist_max = 0.0;
    double win_max = 0.0;
};

int ceil_div_int(int a, int b) {
    return (a + b - 1) / b;
}

int align_up_int(int a, int unit) {
    return ceil_div_int(a, unit) * unit;
}

int64_t ceil_div_i64(int64_t a, int64_t b) {
    return (a + b - 1) / b;
}

bool is_factorized_height(int64_t h) {
    switch (h) {
    case 30:
    case 48:
    case 132:
    case 260:
    case 264:
    case 300:
    case 516:
    case 520:
    case 768:
    case 1152:
    case 1536:
        return true;
    default:
        return false;
    }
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
            if (d == 3)
                per_elem += 8.0;
            else if (d == 5)
                per_elem += 10.0;
            else if (d == 7)
                per_elem += 14.0;
            else
                per_elem += 2.2 * static_cast<double>(d);
            x /= d;
        }
    }
    if (x > 1) {
        if (x == 3)
            per_elem += 8.0;
        else if (x == 5)
            per_elem += 10.0;
        else if (x == 7)
            per_elem += 14.0;
        else
            per_elem += 2.2 * static_cast<double>(x);
    }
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

    // Derive SM FFT pipe efficiency and per-SM L2 port width solely from
    // queried architectural attributes (zero GPU-name branches):
    //   - max_threads_per_sm <= 1024: half warp-slot SM with 32B L1/L2 port (cc 7.5);
    //   - cores_per_sm <= 64 (2048 thr/SM): dedicated FP32 + INT32 dual-pipe (cc 7.0/8.0);
    //   - cores_per_sm == 128: shared second FP32/INT32 pipe (cc 8.6/8.9/9.0/12.0).
    double pipe_factor = 1.0;
    double l2_b_per_cycle_sm = 24.0;
    if (hw.max_threads_per_sm > 0 && hw.max_threads_per_sm <= 1024) {
        pipe_factor = 0.72;
        l2_b_per_cycle_sm = 10.0;
    } else if (cores_per_sm <= 64.0) {
        pipe_factor = 1.35;
        l2_b_per_cycle_sm = 24.0;
    }

    r.sm_fft_flops_per_us = std::max(1.0, kAnalyticalFftEff * pipe_factor * sm_peak_fma_flops_per_us);
    r.sm_smem_bytes_per_us = std::max(1.0, 64.0 * r.core_ghz * 1e3);
    r.b_dram_bp_us = std::max(1.0, kAnalyticalDramEff * std::max(peak_dram_gbps, 50.0) * 1e3);
    r.b_l2_bp_us = std::max(1.0, r.sm * l2_b_per_cycle_sm * r.core_ghz * 1e3);
    r.l_eager_us = kLaunchEagerUs;
    r.l_graph_us = kLaunchGraphUs;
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
        const double cap = std::min({hw.persist_max, hw.win_max, 0.56 * hw.l2_bytes});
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

    if (persistent_items > 0) {
        const double iters_per_sm = static_cast<double>(ceil_div_i64(persistent_items, sm));
        const double eta_p = occ_efficiency(static_cast<double>(w_cta));
        const double t_item =
            std::max(cta_flops / (hw.sm_fft_flops_per_us * eta_p),
                     cta_smem_bytes / (hw.sm_smem_bytes_per_us * eta_p)) +
            sync_us;
        return iters_per_sm * t_item;
    }

    if (n_ctas <= 0)
        return 0.0;

    const double eta = occ_efficiency(static_cast<double>(r * w_cta));
    const double t_wave =
        std::max((static_cast<double>(r) * cta_flops) / (hw.sm_fft_flops_per_us * eta),
                 (static_cast<double>(r) * cta_smem_bytes) / (hw.sm_smem_bytes_per_us * eta)) +
        sync_us;

    const int64_t ctas_on_busiest_sm = ceil_div_i64(n_ctas, sm);
    const int64_t full_waves = ctas_on_busiest_sm / r;
    const int64_t rem_ctas = ctas_on_busiest_sm % r;
    double total = static_cast<double>(full_waves) * t_wave;
    if (rem_ctas > 0) {
        const double eta_rem = occ_efficiency(static_cast<double>(rem_ctas * w_cta));
        const double t_rem =
            std::max((static_cast<double>(rem_ctas) * cta_flops) / (hw.sm_fft_flops_per_us * eta_rem),
                     (static_cast<double>(rem_ctas) * cta_smem_bytes) / (hw.sm_smem_bytes_per_us * eta_rem)) +
            sync_us;
        total += t_rem;
    }
    return total;
}

double tap_solve_flops_per_bin(int kh) {
    return 4.0 * static_cast<double>(kh) + 18.0;
}

double scaled_pack_flops(bool uses_tma) {
    return uses_tma ? 10.0 : 26.0;
}

double scaled_unpack_flops(bool uses_tma) {
    return uses_tma ? 5.0 : 16.0;
}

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
        const int r = compute_active_blocks_per_sm(hw, attrs);
        out.r = std::max(1, r);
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

double predict_single_pass_us(S1Path path, bool is_fused_pad,
                              int64_t H0, int64_t W0, int64_t H, int64_t W,
                              int64_t planes, int64_t C, int kh, int64_t io_bytes,
                              bool needs_align_clone,
                              const StageOcc &occ, const HwRates &hw, bool is_graph) {
    const int64_t half = W / 2 + 1;
    const double l_launch = is_graph ? hw.l_graph_us : hw.l_eager_us;
    const double v_in = static_cast<double>(H0 * W0 * io_bytes);
    const double v_out = static_cast<double>(H0 * W0 * io_bytes);
    const double v_taps_total = static_cast<double>(C * half * kh * 8 + H * 8);
    const double h_taps = std::min(1.0, (kL2EffFrac * hw.l2_bytes) / std::max(1.0, v_taps_total));

    double cta_flops = 0.0;
    double cta_smem = 0.0;
    double cta_barriers = 12.0;
    if (path == S1Path::ZSplit) {
        cta_flops =
            (static_cast<double>(H) / 2.0) * 2.0 * c2c_fft_flops(W) +
            static_cast<double>(half) * (2.0 * c2c_fft_flops(H) + static_cast<double>(H) * tap_solve_flops_per_bin(kh)) +
            8.0 * static_cast<double>(H * W);
        cta_smem = 2.0 * static_cast<double>(H * W) * 4.0 +
                   4.0 * static_cast<double>(H * half) * 8.0 +
                   2.0 * static_cast<double>(H * W) * 8.0;
        cta_barriers = 12.0;
    } else if (path == S1Path::FusedGen) {
        cta_flops =
            static_cast<double>(H) * 2.0 * r2c_fft_flops(W) +
            static_cast<double>(half) * (2.0 * c2c_fft_flops(H) + static_cast<double>(H) * tap_solve_flops_per_bin(kh));
        cta_smem = 4.0 * static_cast<double>(H * half) * 8.0 + 2.0 * static_cast<double>(H * W) * 8.0;
        const double fpb = (H == 128 || W == 128) ? 16.0 : 8.0;
        cta_barriers = 4.0 + 3.0 * (2.0 * static_cast<double>(H) / fpb + static_cast<double>(half) / fpb);
    } else { // LoopHalf
        cta_flops =
            static_cast<double>(H) * 2.0 * r2c_fft_flops(W) +
            static_cast<double>(half) * (2.0 * c2c_fft_flops(H) + static_cast<double>(H) * tap_solve_flops_per_bin(kh)) +
            2.0 * static_cast<double>(H * half) * (scaled_pack_flops(true) + scaled_unpack_flops(true));
        cta_smem = 4.0 * static_cast<double>(H * half) * 4.0 +
                   2.0 * static_cast<double>(H * W) * 8.0 +
                   4.0 * static_cast<double>(H + half) * 4.0;
        const double fpb = (H == 128 || W == 128) ? 16.0 : 8.0;
        cta_barriers = 6.0 + 5.0 * (2.0 * static_cast<double>(H) / fpb + static_cast<double>(half) / fpb);
    }

    if (is_fused_pad)
        cta_flops += 10.0 * static_cast<double>(H * W);

    const double a_bytes = static_cast<double>(planes) * (v_in + v_out) + v_taps_total;
    const double d_bytes = static_cast<double>(planes) * (v_in + v_out) + (1.0 - h_taps) * v_taps_total;
    const double t_dram = d_bytes / hw.b_dram_bp_us;
    const double t_l2 = a_bytes / hw.b_l2_bp_us;
    const double t_comp = wave_compute_us(planes, occ.r, occ.warps, cta_flops, cta_smem, cta_barriers, hw);
    double total = l_launch + std::max({t_dram, t_l2, t_comp});

    if (needs_align_clone) {
        const double copy_bytes = static_cast<double>(planes) * v_in;
        const double h_cp = l2_hit_fraction(copy_bytes, copy_bytes, false, hw);
        total += l_launch + std::max((copy_bytes * (2.0 - h_cp)) / hw.b_dram_bp_us,
                                     (2.0 * copy_bytes) / hw.b_l2_bp_us);
    }
    return total;
}

double predict_fallback_folded_us(int64_t H, int64_t W, int64_t planes, int64_t C,
                                  int64_t io_bytes, const HwRates &hw, bool is_graph) {
    const int64_t half = W / 2 + 1;
    const double l_launch = is_graph ? hw.l_graph_us : hw.l_eager_us;
    const double v_in = static_cast<double>(H * W * io_bytes);
    const double v_out = v_in;
    const double v_fp32 = static_cast<double>(H * W * 4);
    const double v_spec = static_cast<double>(H * half * 8);
    const double v_fb = static_cast<double>(C * H * half * 8);
    const int64_t hw_elems = H * W;
    const bool pow2 = (hw_elems > 0) && ((hw_elems & (hw_elems - 1)) == 0);

    const double p = static_cast<double>(planes);
    const double w_folded = p * (2.0 * v_fp32 + 2.0 * v_spec) + v_fb;
    const double h_fp32 = l2_hit_fraction(w_folded, p * (v_in + v_out), false, hw);
    const double miss = 1.0 - h_fp32;

    const double s_cast_in = l_launch + std::max(
        p * (v_in + miss * v_fp32) / hw.b_dram_bp_us,
        p * (v_in + v_fp32) / hw.b_l2_bp_us);
    const double cufft_eff = pow2 ? 0.70 : 0.55;
    const double rfft_row_comp = p * static_cast<double>(H) * r2c_fft_flops(W) /
                                 (hw.sm * hw.sm_fft_flops_per_us * cufft_eff);
    const double rfft_col_comp = p * static_cast<double>(half) * c2c_fft_flops(H) /
                                 (hw.sm * hw.sm_fft_flops_per_us * cufft_eff);
    const double s_rfft_row = l_launch + std::max({
        p * (miss * v_fp32 + miss * v_spec) / hw.b_dram_bp_us,
        p * (v_fp32 + v_spec) / hw.b_l2_bp_us,
        rfft_row_comp});
    const double s_rfft_col = 2.0 * l_launch + std::max({
        p * (2.0 * miss * v_spec) / hw.b_dram_bp_us,
        p * (2.0 * v_spec) / hw.b_l2_bp_us,
        rfft_col_comp});
    const double h_fb = std::min(1.0, (kL2EffFrac * hw.l2_bytes) / std::max(1.0, v_fb));
    const double s_corr = 4.0 * l_launch + std::max({
        (p * 2.0 * miss * v_spec + (1.0 - h_fb) * v_fb) / hw.b_dram_bp_us,
        (p * 2.0 * v_spec + v_fb) / hw.b_l2_bp_us,
        p * static_cast<double>(half * H) * 18.0 / (hw.sm * hw.sm_fft_flops_per_us * cufft_eff)});
    const double s_irfft_col = 2.0 * l_launch + std::max({
        p * (2.0 * miss * v_spec) / hw.b_dram_bp_us,
        p * (2.0 * v_spec) / hw.b_l2_bp_us,
        rfft_col_comp});
    const double s_irfft_row = l_launch + std::max({
        p * (miss * v_spec + miss * v_fp32) / hw.b_dram_bp_us,
        p * (v_spec + v_fp32) / hw.b_l2_bp_us,
        rfft_row_comp});
    const double s_mul = pow2 ? 0.0 : (l_launch + std::max(
        p * (2.0 * miss * v_fp32) / hw.b_dram_bp_us,
        p * (2.0 * v_fp32) / hw.b_l2_bp_us));
    const double s_cast_out = l_launch + std::max(
        p * (miss * v_fp32 + v_out) / hw.b_dram_bp_us,
        p * (v_fp32 + v_out) / hw.b_l2_bp_us);
    return s_cast_in + s_rfft_row + s_rfft_col + s_corr + s_irfft_col + s_irfft_row + s_mul + s_cast_out;
}

double predict_three_pass_us(bool scaled, bool is_fused_pad, bool row_dx,
                             int64_t chunk, bool use_persist,
                             int64_t H0, int64_t W0, int64_t H, int64_t W,
                             int64_t planes, int64_t C, int kh, int64_t io_bytes,
                             int64_t pitch, int64_t col_groups,
                             const StageOcc &occ_r2c, const StageOcc &occ_col, const StageOcc &occ_c2r,
                             const HwRates &hw, bool is_graph) {
    const int64_t half = W / 2 + 1;
    const double l_launch = is_graph ? hw.l_graph_us : hw.l_eager_us;
    const double v_in = static_cast<double>(H0 * W0 * io_bytes);
    const double v_out = static_cast<double>(H0 * W0 * io_bytes);
    const double v_taps_total = static_cast<double>(C * half * kh * 8 + H * 8);
    const double h_taps = std::min(1.0, (kL2EffFrac * hw.l2_bytes) / std::max(1.0, v_taps_total));

    const double spec_elem_b = scaled ? 4.0 : 8.0;
    const double v_spec = static_cast<double>(H * pitch) * spec_elem_b;
    const double v_scale_row = scaled ? static_cast<double>(H * 4) : 0.0;
    const double v_scale_col = scaled ? static_cast<double>(half * 4) : 0.0;
    const double v_io_tmp = (is_fused_pad || row_dx) ? 0.0 : static_cast<double>(H * W * 4);

    const int64_t rows_per_blk = occ_r2c.rows_or_cols > 0
        ? static_cast<int64_t>(occ_r2c.rows_or_cols)
        : (W >= 512 ? 4 : 8);
    const int64_t row_ctas_per_plane = ceil_div_i64(H, rows_per_blk);
    const double rows_per_cta = static_cast<double>(H) / static_cast<double>(std::max<int64_t>(1, row_ctas_per_plane));
    const int64_t groups = std::max<int64_t>(1, col_groups);
    const double cols_per_cta = static_cast<double>(half) / static_cast<double>(groups);

    const bool factorized = is_factorized_height(H);
    const double pad_extra_flops = is_fused_pad ? (10.0 * rows_per_cta * static_cast<double>(W)) : 0.0;
    const bool row_pack_tma = is_fused_pad ? true : occ_r2c.uses_tma;
    const bool col_pack_tma = is_fused_pad ? true : occ_col.uses_tma;

    const double r2c_cta_flops =
        rows_per_cta * r2c_fft_flops(W) + pad_extra_flops +
        (scaled ? rows_per_cta * static_cast<double>(half) * scaled_pack_flops(row_pack_tma) : 0.0);
    const double r2c_cta_smem =
        rows_per_cta * static_cast<double>(W) * 8.0 +
        (scaled ? rows_per_cta * static_cast<double>(half) * 4.0 : 0.0);
    const double r2c_barriers = scaled ? (row_pack_tma ? 3.0 : 5.0) : 2.0;

    const double c2r_cta_flops =
        rows_per_cta * r2c_fft_flops(W) + pad_extra_flops +
        (scaled ? rows_per_cta * static_cast<double>(half) * scaled_unpack_flops(row_pack_tma) : 0.0);
    const double c2r_cta_smem =
        rows_per_cta * static_cast<double>(W) * 8.0 +
        (scaled ? rows_per_cta * static_cast<double>(half) * 4.0 : 0.0);
    const double c2r_barriers = scaled ? (row_pack_tma ? 3.0 : 5.0) : 2.0;

    const double col_fft_base = 2.0 * c2c_fft_flops(H) * (factorized ? 1.35 : 1.0);
    const double col_cta_flops = cols_per_cta * (
        col_fft_base +
        static_cast<double>(H) * tap_solve_flops_per_bin(kh) +
        (scaled ? static_cast<double>(H) * (scaled_pack_flops(col_pack_tma) + scaled_unpack_flops(col_pack_tma)) : 0.0));
    const double col_tile_bytes = 2.0 * static_cast<double>(H) * cols_per_cta * spec_elem_b;
    const double col_fft_smem = 2.0 * static_cast<double>(H) * cols_per_cta * (factorized ? 16.0 : 10.0);
    const double col_cta_smem = col_tile_bytes + col_fft_smem + (scaled ? static_cast<double>(H) * 8.0 : 0.0);
    const double col_barriers = (scaled ? (col_pack_tma ? 7.0 : 10.0) : 5.0) + (factorized ? 8.0 : 0.0);

    double total_us = (use_persist && !is_graph) ? kPersistSetupUs : 0.0;
    const int64_t c_step = std::clamp<int64_t>(chunk, 1, std::min(planes, ff::kMaxGridY));
    const int64_t sm_i = std::max<int64_t>(1, static_cast<int64_t>(hw.sm));

    for (int64_t first = 0; first < planes; first += c_step) {
        const int64_t cj_i = std::min(c_step, planes - first);
        const double cj = static_cast<double>(cj_i);
        const double w_inter = cj * (v_spec + v_scale_row + v_scale_col + v_io_tmp);
        const double w_io = cj * (v_in + v_out);
        const double h_l2 = l2_hit_fraction(w_inter, w_io, use_persist && !is_graph, hw);
        const double miss = 1.0 - h_l2;

        const double taps_chunk_l2 = std::min(v_taps_total, cj * static_cast<double>(half * kh * 8));
        const double taps_chunk_dram = (first == 0) ? (1.0 - h_taps) * taps_chunk_l2 : 0.0;

        // Stage 1: Row R2C
        double stage1_us = 0.0;
        if (!is_fused_pad && !row_dx) {
            const double a_c1 = cj * (v_in + v_io_tmp);
            const double d_c1 = cj * v_in + miss * cj * v_io_tmp;
            const double t_c1 = l_launch + std::max(d_c1 / hw.b_dram_bp_us, a_c1 / hw.b_l2_bp_us);
            const double a_r1 = cj * (v_io_tmp + v_spec);
            const double d_r1 = miss * cj * (v_io_tmp + v_spec);
            const double t_comp_r1 = wave_compute_us(cj_i * row_ctas_per_plane, occ_r2c.r, occ_r2c.warps,
                                                     r2c_cta_flops, r2c_cta_smem, r2c_barriers, hw);
            const double t_r1 = l_launch + std::max({d_r1 / hw.b_dram_bp_us, a_r1 / hw.b_l2_bp_us, t_comp_r1});
            stage1_us = t_c1 + t_r1;
        } else {
            const double a_r1 = cj * (v_in + v_spec + v_scale_row);
            const double d_r1 = cj * v_in + miss * cj * (v_spec + v_scale_row);
            const double t_comp_r1 = wave_compute_us(cj_i * row_ctas_per_plane, occ_r2c.r, occ_r2c.warps,
                                                     r2c_cta_flops, r2c_cta_smem, r2c_barriers, hw);
            stage1_us = l_launch + std::max({d_r1 / hw.b_dram_bp_us, a_r1 / hw.b_l2_bp_us, t_comp_r1});
        }

        // Stage 2: Column FFT * G * IFFT
        const int64_t col_items = cj_i * groups;
        const int64_t pipe2_items = (occ_col.active_pipe2 && col_items >= 2 * sm_i) ? col_items : 0;
        const double a_col = cj * (2.0 * v_spec + v_scale_row + v_scale_col) + taps_chunk_l2;
        const double d_col = miss * cj * (2.0 * v_spec + v_scale_row + v_scale_col) + taps_chunk_dram;
        const double t_comp_col = wave_compute_us(col_items, occ_col.r, occ_col.warps,
                                                  col_cta_flops, col_cta_smem, col_barriers, hw,
                                                  pipe2_items);
        const double stage2_us = l_launch + std::max({d_col / hw.b_dram_bp_us, a_col / hw.b_l2_bp_us, t_comp_col});

        // Stage 3: Row C2R
        double stage3_us = 0.0;
        if (!is_fused_pad && !row_dx) {
            const double a_r3 = cj * (v_spec + v_io_tmp);
            const double d_r3 = miss * cj * (v_spec + v_io_tmp);
            const double t_comp_r3 = wave_compute_us(cj_i * row_ctas_per_plane, occ_c2r.r, occ_c2r.warps,
                                                     c2r_cta_flops, c2r_cta_smem, c2r_barriers, hw);
            const double t_r3 = l_launch + std::max({d_r3 / hw.b_dram_bp_us, a_r3 / hw.b_l2_bp_us, t_comp_r3});
            const double a_c3 = cj * (v_io_tmp + v_out);
            const double d_c3 = miss * cj * v_io_tmp + cj * v_out;
            const double t_c3 = l_launch + std::max(d_c3 / hw.b_dram_bp_us, a_c3 / hw.b_l2_bp_us);
            stage3_us = t_r3 + t_c3;
        } else {
            const double a_r3 = cj * (v_spec + v_scale_col + v_out);
            const double d_r3 = miss * cj * (v_spec + v_scale_col) + cj * v_out;
            const double t_comp_r3 = wave_compute_us(cj_i * row_ctas_per_plane, occ_c2r.r, occ_c2r.warps,
                                                     c2r_cta_flops, c2r_cta_smem, c2r_barriers, hw);
            stage3_us = l_launch + std::max({d_r3 / hw.b_dram_bp_us, a_r3 / hw.b_l2_bp_us, t_comp_r3});
        }

        total_us += stage1_us + stage2_us + stage3_us;
    }
    return total_us;
}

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
        // Also check wave-aligned chunk between bal and max_c without adding launches.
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
        const int64_t b55 = static_cast<int64_t>(0.55 * static_cast<double>(hw.l2_bytes));
        add_balanced(b55 / plane_bytes);

        const int64_t b72 = static_cast<int64_t>(kL2EffFrac * static_cast<double>(hw.l2_bytes));
        add_balanced(b72 / plane_bytes);
        const int64_t denom_eff = std::max<int64_t>(1, plane_bytes + io_plane_bytes / 2);
        add_balanced(b72 / denom_eff);

        if (allow_persist && hw.persist_max > 0 && hw.win_max > 0 && persist_bytes > 0) {
            const int64_t p_cap = std::min<int64_t>({
                hw.persist_max, hw.win_max,
                static_cast<int64_t>(0.56 * static_cast<double>(hw.l2_bytes))});
            add_balanced(p_cap / persist_bytes);
        }
    }
    std::sort(chunks.begin(), chunks.end());
    chunks.erase(std::unique(chunks.begin(), chunks.end()), chunks.end());
    return chunks;
}

S1Plan optimize_three_pass(S1Path path, bool scaled, bool is_fused_pad, bool row_dx,
                           int64_t H0, int64_t W0, int64_t H, int64_t W,
                           int64_t planes, int64_t C, int kh, int64_t io_bytes,
                           int64_t pitch, int64_t col_groups,
                           const StageOcc &occ_r2c, const StageOcc &occ_col, const StageOcc &occ_c2r,
                           const runtime::HardwareProfile &hw, const HwRates &rates,
                           bool is_graph) {
    const int64_t half = W / 2 + 1;
    const int64_t spec_bytes = H * pitch * (scaled ? 4 : 8);
    const int64_t scale_bytes = scaled ? (H + half) * 4 : 0;
    const int64_t io_tmp_bytes = (!is_fused_pad && !row_dx) ? H * W * 4 : 0;
    const int64_t plane_bytes = spec_bytes + scale_bytes + io_tmp_bytes;
    const int64_t io_plane_bytes = 2 * H0 * W0 * io_bytes;

    const bool can_persist = !is_fused_pad && !is_graph && hw.persist_max > 0 && hw.win_max > 0;
    const auto chunks = candidate_chunks(planes, plane_bytes, spec_bytes, io_plane_bytes,
                                         col_groups, hw.sm_count, occ_col.r, hw, can_persist);

    S1Plan best{};
    best.path = path;
    best.pred_us = std::numeric_limits<double>::infinity();

    const int64_t persist_cap = can_persist
        ? std::min<int64_t>({hw.persist_max, hw.win_max,
                             static_cast<int64_t>(0.56 * static_cast<double>(hw.l2_bytes))})
        : 0;

    for (int64_t c : chunks) {
        const double us_nop = predict_three_pass_us(
            scaled, is_fused_pad, row_dx, c, false,
            H0, W0, H, W, planes, C, kh, io_bytes, pitch, col_groups,
            occ_r2c, occ_col, occ_c2r, rates, is_graph);
        if (us_nop < best.pred_us) {
            best = S1Plan{path, c, false, 0, us_nop};
        }
        if (can_persist) {
            const int64_t z_bytes = c * spec_bytes;
            if (z_bytes > 0 && z_bytes <= persist_cap) {
                const double us_p = predict_three_pass_us(
                    scaled, is_fused_pad, row_dx, c, true,
                    H0, W0, H, W, planes, C, kh, io_bytes, pitch, col_groups,
                    occ_r2c, occ_col, occ_c2r, rates, is_graph);
                if (us_p < best.pred_us) {
                    best = S1Plan{path, c, true,
                                  static_cast<size_t>(std::min<int64_t>(z_bytes, hw.win_max)), us_p};
                }
            }
        }
    }
    return best;
}

S1Plan solve_unpadded(const S1Problem &prob, const runtime::HardwareProfile &hw,
                      const HwRates &rates) {
    const int64_t H = prob.H0, W = prob.W0;
    const int64_t planes = prob.B * prob.C;
    const int64_t io_bytes = mixed_elem_bytes(prob.dtype);
    const int64_t pitch = ff::pitch(W);
    const int64_t col_groups = ff::column_groups(H, W);
    const bool is_graph = prob.capturing;
    const bool use_pdl = prob.row_dx_ready && row_tma::pdl_enabled(prob.dev);

    // Legal candidate availability (strictly hardware + semantic constraints).
    const int64_t packed_smem = ff::fused_mixed_smem(H, W, prob.use_taps);
    const bool has_zsplit = packed_smem > 0 && (hw.max_smem <= 0 || packed_smem <= hw.max_smem) &&
                            prob.aligned_out8;
    const int64_t gen_smem = ff::fused_gen_smem(H, W);
    const bool has_fused_gen = prob.use_taps && gen_smem > 0 &&
                               (hw.max_smem <= 0 || gen_smem <= hw.max_smem);
    const int64_t loop_smem = (prob.scaled_mode != ScaledSpectrumMode::Off && prob.use_taps && prob.safe_lambda)
        ? ff::loop_half_smem(H, W) : 0;
    const bool has_loop_half = loop_smem > 0 && (hw.max_smem <= 0 || loop_smem <= hw.max_smem);
    const int64_t col_f_smem = ff::column_smem(H, prob.use_taps);
    const bool has_col_float = col_f_smem > 0 && (hw.max_smem <= 0 || col_f_smem <= hw.max_smem) &&
                               col_groups > 0;
    const int64_t col_h_smem = (prob.scaled_mode != ScaledSpectrumMode::Off && prob.use_taps &&
                                prob.safe_lambda && prob.row_dx_ready)
        ? ff::column_half_smem(H) : 0;
    const bool has_col_half = col_h_smem > 0 && (hw.max_smem <= 0 || col_h_smem <= hw.max_smem) &&
                              col_groups > 0;

    // Explicit CONVERSE2D_SCALED_SPECTRUM=force policy: preserve forced scaled
    // coverage contract while using the cost model to choose optimal chunk/persist.
    if (prob.scaled_mode == ScaledSpectrumMode::Force && prob.safe_lambda &&
        (has_loop_half || has_col_half)) {
        if (has_loop_half) {
            bool loop_preferred = !has_fused_gen;
            if (has_fused_gen) {
                const auto ga = ff::fused_gen_mixed_stage_attrs(H, W, prob.dtype, prob.kh, prob.batch_kernels);
                const auto la = ff::loop_half_stage_attrs(H, W);
                loop_preferred = compute_active_blocks_per_sm(hw, la) > compute_active_blocks_per_sm(hw, ga);
            }
            if (loop_preferred) {
                const auto la = ff::loop_half_stage_attrs(H, W);
                const auto occ = resolve_stage_occ(hw, la, 1, 4);
                const double us = predict_single_pass_us(
                    S1Path::LoopHalf, false, H, W, H, W, planes, prob.C, prob.kh,
                    io_bytes, false, occ, rates, is_graph);
                return S1Plan{S1Path::LoopHalf, planes, false, 0, us};
            }
        }
        if (has_col_half) {
            const auto r2c_a = row_tma::stage_attrs(prob.dev, H, W, prob.dtype, true, false);
            const auto c2r_a = row_tma::stage_attrs(prob.dev, H, W, prob.dtype, true, true);
            const auto col_a = ff::column_half_stage_attrs(prob.dev, H, prob.kh);
            return optimize_three_pass(
                S1Path::ColHalf, true, false, true, H, W, H, W, planes, prob.C, prob.kh,
                io_bytes, pitch, col_groups,
                resolve_stage_occ(hw, r2c_a, 2, 8),
                resolve_stage_occ(hw, col_a, 1, 8),
                resolve_stage_occ(hw, c2r_a, 2, 8),
                hw, rates, is_graph);
        }
    }

    S1Plan best{};
    best.path = S1Path::Fallback;
    best.chunk = planes;
    best.pred_us = prob.allow_fallback
        ? predict_fallback_folded_us(H, W, planes, prob.C, io_bytes, rates, is_graph)
        : std::numeric_limits<double>::infinity();

    auto consider = [&](const S1Plan &cand) {
        if (cand.pred_us < best.pred_us)
            best = cand;
    };

    if (has_zsplit) {
        const auto a = ff::fused_mixed_stage_attrs(H, W, prob.dtype, prob.use_taps, prob.kh, prob.batch_kernels);
        const auto occ = resolve_stage_occ(hw, a, 1, 16);
        const double us = predict_single_pass_us(
            S1Path::ZSplit, false, H, W, H, W, planes, prob.C, prob.kh,
            io_bytes, !prob.aligned_x8, occ, rates, is_graph);
        consider(S1Plan{S1Path::ZSplit, planes, false, 0, us});
    }

    if (has_fused_gen) {
        const auto a = ff::fused_gen_mixed_stage_attrs(H, W, prob.dtype, prob.kh, prob.batch_kernels);
        const auto occ = resolve_stage_occ(hw, a, 1, 8);
        const double us = predict_single_pass_us(
            S1Path::FusedGen, false, H, W, H, W, planes, prob.C, prob.kh,
            io_bytes, false, occ, rates, is_graph);
        consider(S1Plan{S1Path::FusedGen, planes, false, 0, us});
    }

    if (has_loop_half) {
        const auto a = ff::loop_half_stage_attrs(H, W);
        const auto occ = resolve_stage_occ(hw, a, 1, 4);
        const double us = predict_single_pass_us(
            S1Path::LoopHalf, false, H, W, H, W, planes, prob.C, prob.kh,
            io_bytes, false, occ, rates, is_graph);
        consider(S1Plan{S1Path::LoopHalf, planes, false, 0, us});
    }

    if (has_col_float) {
        const auto r2c_a = prob.row_dx_ready
            ? row_tma::stage_attrs(prob.dev, H, W, prob.dtype, false, false)
            : KernelStageAttrs{};
        const auto c2r_a = prob.row_dx_ready
            ? row_tma::stage_attrs(prob.dev, H, W, prob.dtype, false, true)
            : KernelStageAttrs{};
        const auto col_a = ff::column_stage_attrs(prob.dev, H, prob.use_taps, prob.kh,
                                                  prob.batch_kernels, use_pdl);
        consider(optimize_three_pass(
            S1Path::ColFloat, false, false, prob.row_dx_ready, H, W, H, W,
            planes, prob.C, prob.kh, io_bytes, pitch, col_groups,
            resolve_stage_occ(hw, r2c_a, 2, 8),
            resolve_stage_occ(hw, col_a, 2, 8),
            resolve_stage_occ(hw, c2r_a, 2, 8),
            hw, rates, is_graph));
    }

    if (has_col_half) {
        const auto r2c_a = row_tma::stage_attrs(prob.dev, H, W, prob.dtype, true, false);
        const auto c2r_a = row_tma::stage_attrs(prob.dev, H, W, prob.dtype, true, true);
        const auto col_a = ff::column_half_stage_attrs(prob.dev, H, prob.kh);
        consider(optimize_three_pass(
            S1Path::ColHalf, true, false, true, H, W, H, W,
            planes, prob.C, prob.kh, io_bytes, pitch, col_groups,
            resolve_stage_occ(hw, r2c_a, 2, 8),
            resolve_stage_occ(hw, col_a, 1, 8),
            resolve_stage_occ(hw, c2r_a, 2, 8),
            hw, rates, is_graph));
    }

    return best;
}

S1Plan solve_padded(const S1Problem &prob, const runtime::HardwareProfile &hw,
                    const HwRates &rates) {
    const int64_t H0 = prob.H0, W0 = prob.W0;
    const int64_t H = H0 + 2 * prob.pad, W = W0 + 2 * prob.pad;
    const int64_t planes = prob.B * prob.C;
    const int64_t io_bytes = mixed_elem_bytes(prob.dtype);
    const int64_t pitch = ff::pitch(W);
    const bool is_graph = prob.capturing;

    const int64_t zsplit_smem = ff::fused_mixed_smem(H, W, true);
    const bool has_zsplit = zsplit_smem > 0 && (hw.max_smem <= 0 || zsplit_smem <= hw.max_smem);
    const int64_t loop_smem = (prob.scaled_mode != ScaledSpectrumMode::Off && prob.safe_lambda)
        ? ff::loop_half_smem(H, W) : 0;
    const bool has_loop_half = loop_smem > 0 && (hw.max_smem <= 0 || loop_smem <= hw.max_smem);
    const bool has_col_float = ff::padded_column_float_supported(H, W);
    const int64_t col_h_smem = (prob.scaled_mode != ScaledSpectrumMode::Off && prob.safe_lambda)
        ? ff::padded_column_half_smem(H, W) : 0;
    const bool has_col_half = col_h_smem > 0 && (hw.max_smem <= 0 || col_h_smem <= hw.max_smem);

    // Explicit force policy for padded s=1: preserve forced scaled coverage contract.
    if (prob.scaled_mode == ScaledSpectrumMode::Force && prob.safe_lambda && !has_zsplit) {
        if (has_loop_half) {
            const auto la = ff::loop_half_stage_attrs(H, W);
            const auto occ = resolve_stage_occ(hw, la, 1, 4);
            const double us = predict_single_pass_us(
                S1Path::LoopHalf, true, H0, W0, H, W, planes, prob.C, prob.kh,
                io_bytes, false, occ, rates, is_graph);
            return S1Plan{S1Path::LoopHalf, planes, false, 0, us};
        }
        if (has_col_half) {
            const auto ps = ff::padded_column_stage_attrs(H, W, true);
            return optimize_three_pass(
                S1Path::ColHalf, true, true, true, H0, W0, H, W,
                planes, prob.C, prob.kh, io_bytes, pitch, ps.col_groups,
                resolve_stage_occ(hw, ps.row_r2c, 2, 8),
                resolve_stage_occ(hw, ps.col, 1, 8),
                resolve_stage_occ(hw, ps.row_c2r, 2, 8),
                hw, rates, is_graph);
        }
    }

    S1Plan best{};
    best.path = S1Path::Fallback;
    best.chunk = planes;
    best.pred_us = std::numeric_limits<double>::infinity();

    // Evaluate explicit pad -> unpadded s=1 -> contiguous crop fallback
    // (returning S1Path::Fallback lets dispatch.cpp run at::pad + fixed_filter + slice).
    if (prob.allow_fallback) {
        S1Problem inner = prob;
        inner.H0 = H;
        inner.W0 = W;
        inner.pad = 0;
        inner.aligned_x8 = true;
        inner.aligned_out8 = true;
        inner.row_dx_ready = row_tma::supported(prob.dev, H, W, prob.dtype, nullptr);
        const S1Plan inner_plan = solve_unpadded(inner, hw, rates);
        const double l_launch = is_graph ? rates.l_graph_us : rates.l_eager_us;
        const double pad_in = static_cast<double>(planes * H0 * W0 * io_bytes);
        const double pad_out = static_cast<double>(planes * H * W * io_bytes);
        const double h_pad = l2_hit_fraction(pad_out, pad_in, false, rates);
        const double t_pad = 3.0 * l_launch + std::max(
            (pad_in + (1.0 - h_pad) * pad_out) / rates.b_dram_bp_us,
            (pad_in + pad_out) / rates.b_l2_bp_us);
        const double t_crop = l_launch + std::max(
            ((1.0 - h_pad) * pad_out + pad_in) / rates.b_dram_bp_us,
            (pad_out + pad_in) / rates.b_l2_bp_us);
        best.pred_us = t_pad + inner_plan.pred_us + t_crop;
    }

    auto consider = [&](const S1Plan &cand) {
        if (cand.pred_us < best.pred_us)
            best = cand;
    };

    if (has_zsplit) {
        const auto a = ff::fused_mixed_stage_attrs(H, W, prob.dtype, true, prob.kh, prob.batch_kernels);
        const auto occ = resolve_stage_occ(hw, a, 1, 16);
        const double us = predict_single_pass_us(
            S1Path::ZSplit, true, H0, W0, H, W, planes, prob.C, prob.kh,
            io_bytes, false, occ, rates, is_graph);
        consider(S1Plan{S1Path::ZSplit, planes, false, 0, us});
    }

    if (has_loop_half) {
        const auto a = ff::loop_half_stage_attrs(H, W);
        const auto occ = resolve_stage_occ(hw, a, 1, 4);
        const double us = predict_single_pass_us(
            S1Path::LoopHalf, true, H0, W0, H, W, planes, prob.C, prob.kh,
            io_bytes, false, occ, rates, is_graph);
        consider(S1Plan{S1Path::LoopHalf, planes, false, 0, us});
    }

    if (has_col_float) {
        const auto ps = ff::padded_column_stage_attrs(H, W, false);
        consider(optimize_three_pass(
            S1Path::ColFloat, false, true, true, H0, W0, H, W,
            planes, prob.C, prob.kh, io_bytes, pitch, ps.col_groups,
            resolve_stage_occ(hw, ps.row_r2c, 2, 8),
            resolve_stage_occ(hw, ps.col, 2, 8),
            resolve_stage_occ(hw, ps.row_c2r, 2, 8),
            hw, rates, is_graph));
    }

    if (has_col_half) {
        const auto ps = ff::padded_column_stage_attrs(H, W, true);
        consider(optimize_three_pass(
            S1Path::ColHalf, true, true, true, H0, W0, H, W,
            planes, prob.C, prob.kh, io_bytes, pitch, ps.col_groups,
            resolve_stage_occ(hw, ps.row_r2c, 2, 8),
            resolve_stage_occ(hw, ps.col, 1, 8),
            resolve_stage_occ(hw, ps.row_c2r, 2, 8),
            hw, rates, is_graph));
    }

    return best;
}

double predict_alias_three_pass_us(bool scaled, bool nearest, bool hr_row_dx,
                                   int64_t chunk, bool use_persist,
                                   int64_t H, int64_t W, int64_t scale,
                                   int64_t planes, int64_t C, int kh, int64_t io_bytes,
                                   int64_t pitch, int64_t alias_groups,
                                   const StageOcc &occ_r2c, const StageOcc &occ_col,
                                   const StageOcc &occ_c2r,
                                   const HwRates &hw, bool is_graph) {
    const int64_t Hs = H * scale, Ws = W * scale;
    const int64_t lr_half = W / 2 + 1;
    const int64_t hr_half = Ws / 2 + 1;
    const double l_launch = is_graph ? hw.l_graph_us : hw.l_eager_us;

    const double v_lr_io = static_cast<double>(H * W * io_bytes);
    const double v_hr_io = static_cast<double>(Hs * Ws * io_bytes);
    const double v_lr_f32 = static_cast<double>(H * W * 4);
    const double v_hr_f32 = static_cast<double>(Hs * Ws * 4);
    const double v_fy = static_cast<double>(H * lr_half * 8);
    const double v_taps_total =
        static_cast<double>(C * hr_half * kh * 8 + Hs * 8 + (nearest ? hr_half * 8 : 0));
    const double h_taps = std::min(1.0, (kL2EffFrac * hw.l2_bytes) / std::max(1.0, v_taps_total));

    const double spec_elem_b = scaled ? 4.0 : 8.0;
    const double v_spec = static_cast<double>(Hs * pitch) * spec_elem_b;
    const double v_scale_row = (scaled && !nearest) ? static_cast<double>(Hs * 4) : 0.0;
    const double v_scale_col = scaled ? static_cast<double>(hr_half * 4) : 0.0;
    const double v_io_hr_tmp = hr_row_dx ? 0.0 : v_hr_f32;

    const int64_t rows_per_blk = occ_c2r.rows_or_cols > 0
        ? static_cast<int64_t>(occ_c2r.rows_or_cols)
        : (Ws >= 512 ? 4 : (Ws >= 256 ? 8 : 16));
    const int64_t row_ctas_per_plane = ceil_div_i64(Hs, rows_per_blk);
    const double rows_per_cta =
        static_cast<double>(Hs) / static_cast<double>(std::max<int64_t>(1, row_ctas_per_plane));

    const int64_t groups = std::max<int64_t>(1, alias_groups);
    const double f_cols = static_cast<double>(
        occ_col.rows_or_cols > 0 ? occ_col.rows_or_cols : static_cast<int>(scale * 4));
    const double g_lanes = std::max(1.0, f_cols / static_cast<double>(scale));
    const bool factorized = is_factorized_height(Hs);
    const bool pow2_lr = (H * W > 0) && (((H * W) & (H * W - 1)) == 0);
    const double cufft_eff_lr = pow2_lr ? 0.70 : 0.55;

    // HR row transforms retain their exact TMA vs portable pack/unpack overhead
    // from cufftdx_row_tma.cu.
    const double r2c_cta_flops = rows_per_cta * (
        r2c_fft_flops(Ws) + (scaled ? static_cast<double>(hr_half) * scaled_pack_flops(occ_r2c.uses_tma) : 0.0));
    const double r2c_cta_smem =
        rows_per_cta * static_cast<double>(Ws) * 8.0 +
        (scaled ? rows_per_cta * static_cast<double>(hr_half) * 4.0 : 0.0);
    const double r2c_barriers = scaled ? (occ_r2c.uses_tma ? 3.0 : 5.0) : 2.0;

    const double c2r_cta_flops = rows_per_cta * (
        r2c_fft_flops(Ws) + (scaled ? static_cast<double>(hr_half) * scaled_unpack_flops(occ_c2r.uses_tma) : 0.0));
    const double c2r_cta_smem =
        rows_per_cta * static_cast<double>(Ws) * 8.0 +
        (scaled ? rows_per_cta * static_cast<double>(hr_half) * 4.0 : 0.0);
    const double c2r_barriers = scaled ? (occ_c2r.uses_tma ? 3.0 : 5.0) : 2.0;

    // Alias column kernels (ColFloat vs ColHalf) share symmetric memory transfer
    // structure (both TMA on sm_90+ !nearest, both scalar strided loops otherwise),
    // so only the pure scale+pack/unpack arithmetic differentiates ColHalf.
    const double n_col_ffts = nearest ? 1.0 : 2.0;
    const double col_fft_base = n_col_ffts * c2c_fft_flops(Hs) * (factorized ? 1.35 : 1.0);
    const double solve_per_bin = 4.0 * static_cast<double>(kh) + (nearest ? 42.0 : 28.0);
    const double pack_unpack_per_bin = scaled
        ? (nearest ? scaled_pack_flops(true) : (scaled_pack_flops(true) + scaled_unpack_flops(true)))
        : 0.0;
    const double col_cta_flops =
        f_cols * (col_fft_base + static_cast<double>(Hs) * (solve_per_bin + pack_unpack_per_bin));
    const double col_tile_bytes = (nearest ? 1.0 : 2.0) * static_cast<double>(Hs) * f_cols * spec_elem_b;
    const double col_fft_smem = n_col_ffts * static_cast<double>(Hs) * f_cols * (factorized ? 16.0 : 10.0);
    const double col_alias_smem = 2.0 * static_cast<double>(H) * g_lanes * 8.0 +
                                  2.0 * static_cast<double>(H) * f_cols * 12.0;
    const double col_scale_smem = scaled ? (static_cast<double>(nearest ? 0 : Hs) + static_cast<double>(Hs)) * 4.0 : 0.0;
    const double col_cta_smem = col_tile_bytes + col_fft_smem + col_alias_smem + col_scale_smem;
    const double col_barriers = nearest
        ? ((scaled ? 7.0 : 5.0) + (factorized ? 4.0 : 0.0))
        : (7.0 + (factorized ? 8.0 : 0.0));

    double total_us = (use_persist && !is_graph) ? kPersistSetupUs : 0.0;
    const int64_t c_step = std::clamp<int64_t>(chunk, 1, std::min(planes, ff::kMaxGridY));
    const int64_t sm_i = std::max<int64_t>(1, static_cast<int64_t>(hw.sm));
    const double lr_launches = (H <= 32 && W <= 32) ? 1.0 : 2.0;

    for (int64_t first = 0; first < planes; first += c_step) {
        const int64_t cj_i = std::min(c_step, planes - first);
        const double cj = static_cast<double>(cj_i);
        const double w_inter = cj * (v_spec + v_scale_row + v_scale_col + v_fy + v_lr_f32 + v_io_hr_tmp);
        const double w_io = cj * (v_lr_io + (nearest ? 0.0 : v_hr_io) + v_hr_io);
        const double h_l2 = l2_hit_fraction(w_inter, w_io, use_persist && !is_graph, hw);
        const double miss = 1.0 - h_l2;

        const double taps_chunk_l2 = std::min(
            v_taps_total, cj * static_cast<double>(hr_half * kh * 8 + (nearest ? hr_half * 8 : 0)));
        const double taps_chunk_dram = (first == 0) ? (1.0 - h_taps) * taps_chunk_l2 : 0.0;

        // Stage 0: LR cast + 2D cuFFT R2C
        const double a_lr_c = cj * (v_lr_io + v_lr_f32);
        const double d_lr_c = cj * (v_lr_io + miss * v_lr_f32);
        const double s0_cast = l_launch + std::max(d_lr_c / hw.b_dram_bp_us, a_lr_c / hw.b_l2_bp_us);

        const double lr_fft_comp =
            cj * (static_cast<double>(H) * r2c_fft_flops(W) +
                  static_cast<double>(lr_half) * c2c_fft_flops(H)) /
            (hw.sm * hw.sm_fft_flops_per_us * cufft_eff_lr);
        const double a_lr_f = cj * (v_lr_f32 + v_fy);
        const double d_lr_f = cj * miss * (v_lr_f32 + v_fy);
        const double s0_fft = lr_launches * l_launch + std::max({
            d_lr_f / hw.b_dram_bp_us, a_lr_f / hw.b_l2_bp_us, lr_fft_comp});
        const double stage0_us = s0_cast + s0_fft;

        // Stage 1: HR Row R2C (only when explicit prior x0 is supplied)
        double stage1_us = 0.0;
        if (!nearest) {
            if (!hr_row_dx) {
                const double a_c1 = cj * (v_hr_io + v_io_hr_tmp);
                const double d_c1 = cj * v_hr_io + miss * cj * v_io_hr_tmp;
                const double t_c1 = l_launch + std::max(d_c1 / hw.b_dram_bp_us, a_c1 / hw.b_l2_bp_us);
                const double a_r1 = cj * (v_io_hr_tmp + v_spec);
                const double d_r1 = miss * cj * (v_io_hr_tmp + v_spec);
                const double t_comp_r1 = wave_compute_us(cj_i * row_ctas_per_plane, occ_r2c.r, occ_r2c.warps,
                                                         r2c_cta_flops, r2c_cta_smem, r2c_barriers, hw);
                const double t_r1 = l_launch + std::max({d_r1 / hw.b_dram_bp_us, a_r1 / hw.b_l2_bp_us, t_comp_r1});
                stage1_us = t_c1 + t_r1;
            } else {
                const double a_r1 = cj * (v_hr_io + v_spec + v_scale_row);
                const double d_r1 = cj * v_hr_io + miss * cj * (v_spec + v_scale_row);
                const double t_comp_r1 = wave_compute_us(cj_i * row_ctas_per_plane, occ_r2c.r, occ_r2c.warps,
                                                         r2c_cta_flops, r2c_cta_smem, r2c_barriers, hw);
                stage1_us = l_launch + std::max({d_r1 / hw.b_dram_bp_us, a_r1 / hw.b_l2_bp_us, t_comp_r1});
            }
        }

        // Stage 2: Alias Column Solve
        const int64_t col_items = cj_i * groups;
        const int64_t pipe2_items = (occ_col.active_pipe2 && col_items >= 2 * sm_i) ? col_items : 0;
        const double z_passes = nearest ? 1.0 : 2.0;
        const double a_col = cj * (z_passes * v_spec + v_scale_row + v_scale_col + v_fy) + taps_chunk_l2;
        const double d_col = miss * cj * (z_passes * v_spec + v_scale_row + v_scale_col + v_fy) + taps_chunk_dram;
        const double t_comp_col = wave_compute_us(col_items, occ_col.r, occ_col.warps,
                                                  col_cta_flops, col_cta_smem, col_barriers, hw,
                                                  pipe2_items);
        const double stage2_us = l_launch + std::max({d_col / hw.b_dram_bp_us, a_col / hw.b_l2_bp_us, t_comp_col});

        // Stage 3: HR Row C2R
        double stage3_us = 0.0;
        if (!hr_row_dx) {
            const double a_r3 = cj * (v_spec + v_io_hr_tmp);
            const double d_r3 = miss * cj * (v_spec + v_io_hr_tmp);
            const double t_comp_r3 = wave_compute_us(cj_i * row_ctas_per_plane, occ_c2r.r, occ_c2r.warps,
                                                     c2r_cta_flops, c2r_cta_smem, c2r_barriers, hw);
            const double t_r3 = l_launch + std::max({d_r3 / hw.b_dram_bp_us, a_r3 / hw.b_l2_bp_us, t_comp_r3});
            const double a_c3 = cj * (v_io_hr_tmp + v_hr_io);
            const double d_c3 = miss * cj * v_io_hr_tmp + cj * v_hr_io;
            const double t_c3 = l_launch + std::max(d_c3 / hw.b_dram_bp_us, a_c3 / hw.b_l2_bp_us);
            stage3_us = t_r3 + t_c3;
        } else {
            const double a_r3 = cj * (v_spec + v_scale_col + v_hr_io);
            const double d_r3 = miss * cj * (v_spec + v_scale_col) + cj * v_hr_io;
            const double t_comp_r3 = wave_compute_us(cj_i * row_ctas_per_plane, occ_c2r.r, occ_c2r.warps,
                                                     c2r_cta_flops, c2r_cta_smem, c2r_barriers, hw);
            stage3_us = l_launch + std::max({d_r3 / hw.b_dram_bp_us, a_r3 / hw.b_l2_bp_us, t_comp_r3});
        }

        total_us += stage0_us + stage1_us + stage2_us + stage3_us;
    }
    return total_us;
}

AliasPlan optimize_alias_three_pass(AliasPath path, bool scaled, bool nearest, bool hr_row_dx,
                                    int64_t H, int64_t W, int64_t scale,
                                    int64_t planes, int64_t C, int kh, int64_t io_bytes,
                                    int64_t pitch, int64_t alias_groups,
                                    const StageOcc &occ_r2c, const StageOcc &occ_col,
                                    const StageOcc &occ_c2r,
                                    const runtime::HardwareProfile &hw, const HwRates &rates,
                                    bool is_graph) {
    const int64_t Hs = H * scale, Ws = W * scale;
    const int64_t lr_half = W / 2 + 1, hr_half = Ws / 2 + 1;
    const int64_t spec_bytes = Hs * pitch * (scaled ? 4 : 8);
    const int64_t scale_bytes = scaled ? ((nearest ? 0 : Hs) + hr_half) * 4 : 0;
    const int64_t lr_bytes = H * lr_half * 8 + H * W * 4;
    const int64_t io_hr_tmp = hr_row_dx ? 0 : Hs * Ws * 4;
    const int64_t plane_bytes = spec_bytes + scale_bytes + lr_bytes + io_hr_tmp;
    const int64_t io_plane_bytes = (H * W + (nearest ? 1 : 2) * Hs * Ws) * io_bytes;

    const bool can_persist = !is_graph && hw.persist_max > 0 && hw.win_max > 0;
    const auto chunks = candidate_chunks(planes, plane_bytes, spec_bytes, io_plane_bytes,
                                         alias_groups, hw.sm_count, occ_col.r, hw, can_persist);

    AliasPlan best{};
    best.path = path;
    best.pred_us = std::numeric_limits<double>::infinity();

    const int64_t persist_cap = can_persist
        ? std::min<int64_t>({hw.persist_max, hw.win_max,
                             static_cast<int64_t>(0.56 * static_cast<double>(hw.l2_bytes))})
        : 0;

    for (int64_t c : chunks) {
        const double us_nop = predict_alias_three_pass_us(
            scaled, nearest, hr_row_dx, c, false,
            H, W, scale, planes, C, kh, io_bytes, pitch, alias_groups,
            occ_r2c, occ_col, occ_c2r, rates, is_graph);
        if (us_nop < best.pred_us) {
            best = AliasPlan{path, c, false, 0, us_nop};
        }
        if (can_persist) {
            const int64_t z_bytes = c * spec_bytes;
            if (z_bytes > 0 && z_bytes <= persist_cap) {
                const double us_p = predict_alias_three_pass_us(
                    scaled, nearest, hr_row_dx, c, true,
                    H, W, scale, planes, C, kh, io_bytes, pitch, alias_groups,
                    occ_r2c, occ_col, occ_c2r, rates, is_graph);
                if (us_p < best.pred_us) {
                    best = AliasPlan{path, c, true,
                                     static_cast<size_t>(std::min<int64_t>(z_bytes, hw.win_max)), us_p};
                }
            }
        }
    }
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
    const bool is_graph = prob.capturing;
    const bool use_pdl_f = !prob.nearest && prob.hr_row_dx && row_tma::pdl_enabled(prob.dev);

    const int64_t col_f_smem = ff::alias_smem(Hs, Ws, scale, prob.nearest);
    const bool has_col_float =
        col_f_smem > 0 && (hw.max_smem <= 0 || col_f_smem <= hw.max_smem) && groups > 0;
    const int64_t col_h_smem = (prob.scaled_mode != ScaledSpectrumMode::Off &&
                                prob.safe_lambda && prob.hr_row_dx)
        ? ff::alias_column_half_smem(Hs, Ws, scale, prob.nearest) : 0;
    const bool has_col_half =
        col_h_smem > 0 && (hw.max_smem <= 0 || col_h_smem <= hw.max_smem) && groups > 0;

    if (!has_col_float && !has_col_half)
        return AliasPlan{AliasPath::Fallback, planes, false, 0, 0.0};

    auto eval_col_half = [&]() -> AliasPlan {
        const auto r2c_a = prob.nearest
            ? KernelStageAttrs{}
            : row_tma::stage_attrs(prob.dev, Hs, Ws, prob.dtype, true, false);
        const auto c2r_a = row_tma::stage_attrs(prob.dev, Hs, Ws, prob.dtype, true, true);
        const auto col_a = ff::alias_column_half_stage_attrs(
            prob.dev, Hs, W, scale, prob.nearest, prob.kh);
        return optimize_alias_three_pass(
            AliasPath::ColHalf, true, prob.nearest, true,
            H, W, scale, planes, prob.C, prob.kh, io_bytes, pitch, groups,
            resolve_stage_occ(hw, r2c_a, 2, 8),
            resolve_stage_occ(hw, col_a, 1, 8),
            resolve_stage_occ(hw, c2r_a, 2, 8),
            hw, rates, is_graph);
    };

    // Preserve explicit CONVERSE2D_SCALED_SPECTRUM=force contract while letting
    // the analytical cost model optimize chunk size and persistence.
    if (prob.scaled_mode == ScaledSpectrumMode::Force && prob.safe_lambda && has_col_half)
        return eval_col_half();

    AliasPlan best{};
    best.path = AliasPath::Fallback;
    best.chunk = planes;
    best.pred_us = std::numeric_limits<double>::infinity();

    if (has_col_float) {
        const auto r2c_a = (!prob.nearest && prob.hr_row_dx)
            ? row_tma::stage_attrs(prob.dev, Hs, Ws, prob.dtype, false, false)
            : KernelStageAttrs{};
        const auto c2r_a = prob.hr_row_dx
            ? row_tma::stage_attrs(prob.dev, Hs, Ws, prob.dtype, false, true)
            : KernelStageAttrs{};
        const auto col_a = ff::alias_column_stage_attrs(
            prob.dev, Hs, W, scale, prob.nearest, prob.kh, use_pdl_f);
        best = optimize_alias_three_pass(
            AliasPath::ColFloat, false, prob.nearest, prob.hr_row_dx,
            H, W, scale, planes, prob.C, prob.kh, io_bytes, pitch, groups,
            resolve_stage_occ(hw, r2c_a, 2, 8),
            resolve_stage_occ(hw, col_a, 2, 8),
            resolve_stage_occ(hw, c2r_a, 2, 8),
            hw, rates, is_graph);
    }

    if (has_col_half) {
        const AliasPlan cand = eval_col_half();
        if (cand.pred_us < best.pred_us)
            best = cand;
    }

    return best;
}

uint32_t current_env_signature() {
    uint32_t sig = 0;
    const char *tma = std::getenv("CONVERSE2D_TMA");
    if (tma && tma[0] == '0' && tma[1] == '\0')
        sig |= 1u << 0;
    const char *row = std::getenv("CONVERSE2D_ROW_CUFFTDX");
    if (row && *row) {
        if (std::strcmp(row, "0") == 0)
            sig |= 1u << 1;
        else if (std::strcmp(row, "portable") == 0)
            sig |= 1u << 2;
        else if (std::strcmp(row, "force") == 0)
            sig |= 1u << 3;
    }
    const char *p2 = std::getenv("CONVERSE2D_TMA_PIPE2");
    if (p2 && *p2) {
        if (std::strcmp(p2, "0") == 0)
            sig |= 1u << 4;
        else if (std::strcmp(p2, "force") == 0)
            sig |= 1u << 5;
    }
    return sig;
}

struct PlanCacheKey {
    int dev;
    int64_t planes;
    int64_t C;
    int64_t H0;
    int64_t W0;
    int64_t pad;
    int kh;
    int dtype;
    uint32_t flags;
    uint32_t env_sig;

    bool operator==(const PlanCacheKey &o) const {
        return dev == o.dev && planes == o.planes && C == o.C &&
               H0 == o.H0 && W0 == o.W0 && pad == o.pad &&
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
        mix(static_cast<uint64_t>(k.pad));
        mix(static_cast<uint64_t>(k.kh));
        mix(static_cast<uint64_t>(k.dtype));
        mix(static_cast<uint64_t>(k.flags));
        mix(static_cast<uint64_t>(k.env_sig));
        return h;
    }
};

std::mutex g_plan_cache_mutex;
std::unordered_map<PlanCacheKey, S1Plan, PlanCacheKeyHash> &plan_cache_map() {
    static auto *m = new std::unordered_map<PlanCacheKey, S1Plan, PlanCacheKeyHash>();
    return *m;
}

std::unordered_map<PlanCacheKey, AliasPlan, PlanCacheKeyHash> &alias_plan_cache_map() {
    static auto *m = new std::unordered_map<PlanCacheKey, AliasPlan, PlanCacheKeyHash>();
    return *m;
}

} // namespace

const char *alias_path_name(AliasPath path) {
    switch (path) {
    case AliasPath::ColFloat: return "alias_col_float";
    case AliasPath::ColHalf:  return "alias_col_half";
    default:                  return "fallback";
    }
}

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
    // Always select (path, chunk) using the unified eager-consistent model so
    // CUDA Graph capture reuses prewarmed cuFFT plans and stays bit-identical
    // to eager execution; capturing only disables L2 persistence side effects.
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

    S1Plan plan{};
    bool hit = false;
    {
        std::lock_guard<std::mutex> lock(g_plan_cache_mutex);
        const auto &m = plan_cache_map();
        auto it = m.find(key);
        if (it != m.end()) {
            plan = it->second;
            hit = true;
        }
    }

    if (!hit) {
        S1Problem base = prob;
        base.capturing = false;
        const runtime::HardwareProfile hw = runtime::query_hardware(base.dev);
        const HwRates rates = resolve_hw_rates(hw);
        plan = base.pad > 0 ? solve_padded(base, hw, rates)
                            : solve_unpadded(base, hw, rates);
        std::lock_guard<std::mutex> lock(g_plan_cache_mutex);
        auto &m = plan_cache_map();
        if (m.size() >= kMaxPlanCacheEntries)
            m.clear();
        m.emplace(key, plan);
    }

    if (prob.capturing) {
        plan.use_persist = false;
        plan.window_bytes = 0;
    }
    return plan;
}

AliasPlan plan_alias_mixed(const AliasProblem &prob) {
    const uint32_t flags =
        (prob.nearest ? 1u << 0 : 0u) |
        (prob.hr_row_dx ? 1u << 1 : 0u) |
        (prob.safe_lambda ? 1u << 2 : 0u) |
        (static_cast<uint32_t>(prob.scaled_mode) << 4);
    const uint32_t env_sig = current_env_signature();
    const PlanCacheKey key{
        prob.dev, prob.B * prob.C, prob.C, prob.H, prob.W, prob.scale,
        prob.kh, static_cast<int>(prob.dtype), flags, env_sig};

    AliasPlan plan{};
    bool hit = false;
    {
        std::lock_guard<std::mutex> lock(g_plan_cache_mutex);
        const auto &m = alias_plan_cache_map();
        auto it = m.find(key);
        if (it != m.end()) {
            plan = it->second;
            hit = true;
        }
    }

    if (!hit) {
        AliasProblem base = prob;
        base.capturing = false;
        const runtime::HardwareProfile hw = runtime::query_hardware(base.dev);
        const HwRates rates = resolve_hw_rates(hw);
        plan = solve_alias_mixed(base, hw, rates);
        std::lock_guard<std::mutex> lock(g_plan_cache_mutex);
        auto &m = alias_plan_cache_map();
        if (m.size() >= kMaxPlanCacheEntries)
            m.clear();
        m.emplace(key, plan);
    }

    if (prob.capturing) {
        plan.use_persist = false;
        plan.window_bytes = 0;
    }
    return plan;
}

void clear_s1_plan_cache() {
    std::lock_guard<std::mutex> lock(g_plan_cache_mutex);
    plan_cache_map().clear();
    alias_plan_cache_map().clear();
}

#endif // CONVERSE2D_WITH_CUDA

} // namespace converse2d::inference
