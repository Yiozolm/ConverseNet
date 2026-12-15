#undef __CUDA_NO_HALF_OPERATORS__
#undef __CUDA_NO_HALF_CONVERSIONS__
#undef __CUDA_NO_HALF2_OPERATORS__
#undef __CUDA_NO_BFLOAT16_CONVERSIONS__
#include "cufftdx_train.h"

#ifdef CONVERSE2D_WITH_CUFFTDX
#include "../../core/cufftdx_alias.cuh"
#include "train_ops.cuh"

#include <climits>
#include <type_traits>

#ifndef CONVERSE2D_DX_ARCH
#ifdef CONVERSE2D_FIXED_FILTER_SM
#define CONVERSE2D_DX_ARCH CONVERSE2D_FIXED_FILTER_SM
#else
#define CONVERSE2D_DX_ARCH 800
#endif
#endif

namespace converse2d::half_training {
namespace {
namespace dx = converse2d::dx;

struct Pair {
    float x, y;
    __device__ __forceinline__ operator float2() const { return make_float2(x, y); }
};
struct IndepPartial { Pair fg, kp; float power; };
struct NearestPartial { Pair fg, kp, pg; float power; };
static_assert(sizeof(IndepPartial) == 20 && sizeof(NearestPartial) == 28);

template <class Base>
struct TrainAlias : Base {
    using C = typename Base::complex_type;
    static constexpr unsigned EPT = Base::EPT_;
    static constexpr unsigned turns = Base::height / Base::TW_N;
    static constexpr unsigned red_taps = dx::round16(Base::threads * 7u * sizeof(float2));
    static constexpr unsigned red_bytes = red_taps + dx::round16(32u * sizeof(float2));
    template <bool Nearest>
    using Partial = std::conditional_t<Nearest, NearestPartial, IndepPartial>;
    // Each prior row has one spare complex entry for bank padding. On
    // wide transforms reuse those entries for Y when Hs >= H_LR * G.
    template <bool Nearest>
    static constexpr bool fy_in_prior = !Nearest && Base::G_ <= Base::S;
    template <bool Nearest>
    __host__ __device__ static constexpr unsigned bwd_part_bytes() {
        return dx::round16(Base::K_SUB * Base::threads * sizeof(Partial<Nearest>));
    }
    template <bool Nearest, bool Backward>
    __host__ __device__ static constexpr unsigned work_size() {
        if constexpr (!Backward)
            return Base::main_bytes;
        const unsigned fy_bytes = fy_in_prior<Nearest> ? 0u : Base::fy_bytes;
        return dx::umax(dx::umax(Base::tile_bytes, Base::work_bytes),
                        dx::umax(bwd_part_bytes<Nearest>() + fy_bytes, red_bytes));
    }
    template <bool Nearest, bool Backward>
    __host__ __device__ static constexpr unsigned smem_size() {
        return work_size<Nearest, Backward>() + Base::tap_bytes + Base::twid_bytes +
               (Nearest ? Base::uz_bytes : 0) + (Backward && !Nearest ? Base::tile_bytes : 0);
    }

    __host__ __device__ static constexpr unsigned min_blocks(unsigned arch, unsigned bytes, unsigned regs) {
        if constexpr (dx::column_fft_factor(Base::height) != 0 || EPT >= 12)
            return 1;
        return dx::column_min_blocks(arch, Base::threads, bytes, regs + 4u * Base::storage);
    }
};

struct Args {
    float2 *u;
    const float2 *p, *fy;
    float2 *gy;
    const float2 *tab, *twid, *uz;
    const float *lam;
    float2 *grad_tab;
    double *grad_lam;
    int64_t first;
    unsigned channels, W, Ws, lr_half, hr_half, pitch;
    float inv_hw, inv_ws;
    bool batch_kernels, need_p;
    const float2 *tab_lo;
    const float2 *twid_lo;
    const int *needs_df64;
};

struct Column {
    unsigned v;
    bool active, mirrored, owner;
    template <class P>
    __device__ __forceinline__ static Column get(const Args &a, unsigned w0, unsigned lane) {
        const unsigned w = w0 + lane % P::G_;
        const unsigned full = w + (lane / P::G_) * a.W;
        const bool mirrored = full > a.Ws / 2;
        const bool active = w < a.lr_half;
        return {mirrored ? a.Ws - full : full, active, mirrored,
                active && (!mirrored || (w > 0u && 2u * w < a.W))};
    }
};

template <class P, bool Store, bool AddIdentity = true>
__device__ __forceinline__ void tile_io(const Args &a, const typename P::C *source,
                                       typename P::C *dest, typename P::C *tile,
                                       unsigned tid, unsigned w0) {
    using C = typename P::C;
#pragma unroll 1
    for (unsigned e = tid; e < P::height * P::F; e += P::threads) {
        const unsigned row = e / P::F, f = e % P::F;
        const Column col = Column::get<P>(a, w0, f);
        if (Store ? col.owner : col.active) {
            const size_t offset = static_cast<size_t>(row) * a.pitch + col.v;
            C val = Store ? tile[row * P::PADF + f] : source[offset];
            if (col.mirrored)
                val.y = -val.y;
            if constexpr (Store) {
                if constexpr (AddIdentity) {
                    const C old = dest[offset];
                    val = C{fmaf(a.inv_ws, old.x, val.x), fmaf(a.inv_ws, old.y, val.y)};
                }
                dest[offset] = val;
            } else {
                tile[row * P::PADF + f] = val;
            }
        }
    }
}

template <class P>
__device__ __forceinline__ void load_column(
        const Args &a, const typename P::C *source, typename P::C *reg,
        unsigned char *work, unsigned tid, unsigned tx, unsigned f_lane,
        unsigned w0, bool active) {
    using ColF = typename P::ColF;
    using C = typename P::C;
    auto *tile = reinterpret_cast<C *>(work);
    tile_io<P, false>(a, source, nullptr, tile, tid, w0);
    __syncthreads();
#pragma unroll
    for (unsigned i = 0; i < P::EPT; ++i)
        reg[i] = active ? tile[(tx + i * P::TX) * P::PADF + f_lane] : C{0.f, 0.f};
    ColF().execute(reg, work);
    __syncthreads();
}

template <class P, bool AddIdentity>
__device__ __forceinline__ void store_column(
        const Args &a, typename P::C *dest, typename P::C *reg,
        unsigned char *work, unsigned tid, unsigned tx, unsigned f_lane, unsigned w0) {
    using ColI = typename P::ColI;
    auto *tile = reinterpret_cast<typename P::C *>(work);
    ColI().execute(reg, work);
    __syncthreads();
#pragma unroll
    for (unsigned i = 0; i < P::EPT; ++i)
        tile[(tx + i * P::TX) * P::PADF + f_lane] = reg[i];
    __syncthreads();
    tile_io<P, true, AddIdentity>(a, nullptr, dest, tile, tid, w0);
}

// Mirroring conjugates S_c and A_k, and negates the real part of D_k.
// This diagonal map is its own transpose, so the same map pulls back dtab.
__device__ __forceinline__ float2 mirror_tap(float2 t, unsigned m) {
    if (m == 0 || (m & 1u))
        t.y = -t.y;
    else
        t.x = -t.x;
    return t;
}

template <class P, bool Nearest, bool Backward, int KH>
struct Tables {
    float2 *tap, *twid, *uz;

    __device__ __forceinline__ explicit Tables(unsigned char *work) {
        tap = reinterpret_cast<float2 *>(work + P::template work_size<Nearest, Backward>());
        twid = reinterpret_cast<float2 *>(tap + P::tap_bytes / sizeof(float2));
        uz = twid + P::twid_bytes / sizeof(float2);
    }

    __device__ __forceinline__ void load(const Args &a, unsigned tid, unsigned w0, int64_t plane) {
        if (tid < P::F) {
            const Column col = Column::get<P>(a, w0, tid);
            if (col.active) {
                const auto table_plane = a.batch_kernels ? plane : plane % a.channels;
                const auto *src = a.tab + (table_plane * a.hr_half + col.v) * KH;
#pragma unroll
                for (unsigned m = 0; m < KH; ++m) {
                    const float2 t = src[m];
                    tap[tid * KH + m] = col.mirrored ? mirror_tap(t, m) : t;
                }
                if constexpr (Nearest)
                    uz[tid] = taps_detail::nearest_horizontal_factor(a.uz, col.v, col.mirrored);
            }
        }
        for (unsigned e = tid; e < P::TW_N; e += P::threads)
            twid[e] = a.twid[e];
    }

    __device__ __forceinline__ float2 twiddle(unsigned tx, unsigned i) const {
        return dx::sym_twid<P::EPT, P::turns, P::TX>(twid, tx, i);
    }

    __device__ __forceinline__ float2 filter(unsigned f_lane, float2 tw) const {
        return dx::eval_taps<KH>(tap + f_lane * KH, tw);
    }

    template <bool Refine>
    __device__ __forceinline__ float cancel_threshold(unsigned f_lane, float lam, bool enabled) const {
        if constexpr (Nearest && Refine) {
            if (enabled)
                return converse2d::taps_detail::kTapsCancelRatio *
                           converse2d::taps_detail::taps_l1_bound<KH>(tap + f_lane * KH) -
                       lam;
        }
        return -1.0f;
    }

    template <bool Refine>
    __device__ __forceinline__ float2 filter_adaptive(
        unsigned f_lane, float2 tw, unsigned u, const Column &col,
        int64_t table_plane, const Args &a, float cancel_thresh) const {
        const float2 *ctab = tap + f_lane * KH;
        float2 k = dx::eval_taps<KH>(ctab, tw);
        if constexpr (Nearest && Refine) {
            if (__builtin_expect(a.tab_lo != nullptr && fmaxf(fabsf(k.x), fabsf(k.y)) < cancel_thresh, 0)) {
                const auto *src_lo = a.tab_lo + (table_plane * a.hr_half + col.v) * KH;
                k = converse2d::taps_detail::eval_taps_df64_stream<KH>(
                    ctab, src_lo, col.mirrored, tw, __ldg(&a.twid_lo[u]));
            }
        }
        return k;
    }

    __device__ __forceinline__ float2 phi(unsigned f_lane, float2 tw) const {
        return dx::cmul(taps_detail::nearest_repeat_factor<P::S>(tw), uz[f_lane]);
    }
};

template <class P, bool PriorPadding>
__device__ __forceinline__ unsigned observation_index(unsigned h, unsigned g) {
    if constexpr (PriorPadding)
        return (h * P::G_ + g) * P::PADF;
    return h * P::PADG + g;
}

template <class P, bool PriorPadding = false>
__device__ __forceinline__ void load_observation(const Args &a, float2 *tile,
                                                unsigned tid, unsigned w0) {
    const auto *fy = a.fy + static_cast<size_t>(blockIdx.y) * P::H_LR * a.lr_half;
    for (unsigned e = tid; e < P::H_LR * P::G_; e += P::threads) {
        const unsigned h = e / P::G_, g = e % P::G_;
        if (w0 + g < a.lr_half)
            tile[observation_index<P, PriorPadding>(h, g)] = fy[static_cast<size_t>(h) * a.lr_half + w0 + g];
    }
}

__device__ __forceinline__ float2 conj(float2 a) { return make_float2(a.x, -a.y); }

template <class Sum>
__device__ __forceinline__ void add_product(Sum &sum, float2 a, float2 b) {
    sum.x = fmaf(a.x, b.x, fmaf(-a.y, b.y, sum.x));
    sum.y = fmaf(a.x, b.y, fmaf(a.y, b.x, sum.y));
}

template <class P>
__device__ __forceinline__ unsigned partial_index(unsigned m, unsigned lane, unsigned tx) {
    return (m * P::F + lane) * P::TX + tx;
}

template <class P, bool Nearest, int KH, bool Refine = false>
#ifdef __CUDA_ARCH__
__global__ void __launch_bounds__(
    P::threads, Refine ? 1 : P::min_blocks(__CUDA_ARCH__, P::template smem_size<Nearest, false>(), 72))
#else
__global__ void __launch_bounds__(P::threads)
#endif
col_alias_train_fwd_kernel(Args a) {
    extern __shared__ __align__(16) unsigned char work[];
    if constexpr (Nearest) {
        if (a.needs_df64 != nullptr) {
            const bool flag = __ldg(a.needs_df64) != 0;
            if constexpr (Refine) { if (!flag) return; }
            else                  { if (flag)  return; }
        }
    }
    using ColF = typename P::ColF;
    using C = typename P::C;
    constexpr float inv_s2 = 1.f / (P::S * P::S);
    const unsigned tid = dx::column_tid<ColF>();
    const unsigned tx = tid % P::TX, f_lane = tid / P::TX;
    const unsigned w0 = blockIdx.x * P::G_, g = f_lane % P::G_;
    const bool active = w0 + g < a.lr_half;
    const int64_t plane = a.first + blockIdx.y;
    auto *z = reinterpret_cast<C *>(a.u) + static_cast<size_t>(blockIdx.y) * P::height * a.pitch;
    Tables<P, Nearest, false, KH> tables(work);
    tables.load(a, tid, w0, plane);
    C reg[P::storage];
    if constexpr (!Nearest)
        load_column<P>(a, z, reg, work, tid, tx, f_lane, w0, active);

    auto *parts = reinterpret_cast<dx::Part3 *>(work);
    auto *fy = reinterpret_cast<float2 *>(work + P::part_bytes);
    load_observation<P>(a, fy, tid, w0);
    __syncthreads();
    const float lam = a.lam[plane % a.channels];
    [[maybe_unused]] const Column col_f = Column::get<P>(a, w0, f_lane);
    [[maybe_unused]] const int64_t table_plane = a.batch_kernels ? plane : plane % a.channels;
    [[maybe_unused]] const float cancel_thresh =
        active ? tables.template cancel_threshold<Refine>(f_lane, lam, a.tab_lo != nullptr) : -1.0f;
    if (active) {
#pragma unroll
        for (unsigned m = 0; m < P::K_SUB; ++m) {
            float2 kp{};
            float power = 0.f;
#pragma unroll
            for (unsigned di = 0; di < P::S; ++di) {
                const unsigned i = m + di * P::K_SUB;
                const auto tw = tables.twiddle(tx, i);
                const auto k = tables.template filter_adaptive<Refine>(
                    f_lane, tw, tx + i * P::TX, col_f, table_plane, a, cancel_thresh);
                const float2 p = Nearest ? tables.phi(f_lane, tw) : make_float2(reg[i].x, reg[i].y);
                add_product(kp, k, p);
                power = fmaf(k.x, k.x, fmaf(k.y, k.y, power));
            }
            parts[partial_index<P>(m, f_lane, tx)] = {kp.x, kp.y, power};
        }
    }
    __syncthreads();
    if (active) {
#pragma unroll
        for (unsigned m = 0; m < P::K_SUB; ++m) {
            dx::Part3 sum{};
#pragma unroll
            for (unsigned dj = 0; dj < P::S; ++dj) {
                const auto part = parts[partial_index<P>(m, dj * P::G_ + g, tx)];
                sum.sr += part.sr;
                sum.si += part.si;
                sum.pw += part.pw;
            }
            const auto y = fy[(tx + m * P::TX) * P::PADG + g];
            const auto pred = Nearest ? dx::cmul(y, make_float2(sum.sr, sum.si))
                                      : make_float2(sum.sr, sum.si);
            const float den = fmaf(sum.pw, inv_s2, lam);
            const float2 q = make_float2(fmaf(-inv_s2, pred.x, y.x) / den,
                                         fmaf(-inv_s2, pred.y, y.y) / den);
#pragma unroll
            for (unsigned di = 0; di < P::S; ++di) {
                const unsigned i = m + di * P::K_SUB;
                const auto tw = tables.twiddle(tx, i);
                const auto k = tables.template filter_adaptive<Refine>(
                    f_lane, tw, tx + i * P::TX, col_f, table_plane, a, cancel_thresh);
                float2 value{};
                if constexpr (Nearest)
                    value = dx::cmul(y, tables.phi(f_lane, tw));
                add_product(value, conj(k), q);
                reg[i] = C{value.x * a.inv_hw, value.y * a.inv_hw};
            }
        }
    } else if constexpr (Nearest) {
#pragma unroll
        for (unsigned i = 0; i < P::EPT; ++i)
            reg[i] = C{0.f, 0.f};
    }
    store_column<P, !Nearest>(a, z, reg, work, tid, tx, f_lane, w0);
}

template <class P, int KH>
__device__ __forceinline__ void reduce_gradients(
        const Args &a, unsigned char *work, const float2 (&gt)[KH], float gd_hi, float gd_lo,
        unsigned tid, unsigned w0, int64_t plane, unsigned channel) {
    auto *s_gt = reinterpret_cast<float2 *>(work);
    auto *s_gd_warp = reinterpret_cast<float2 *>(work + P::red_taps);
    __syncthreads();
    if (a.grad_tab) {
#pragma unroll
        for (unsigned m = 0; m < KH; ++m)
            s_gt[tid * KH + m] = gt[m];
    }
    if (a.grad_lam)
        converse2d::warp_reduce_two_sum_f32<P::threads>(gd_hi, gd_lo, s_gd_warp, tid);
    __syncthreads();
    if (a.grad_tab) {
        for (unsigned e = tid; e < P::F * KH; e += P::threads) {
            const unsigned f = e / KH, m = e % KH;
            const Column col = Column::get<P>(a, w0, f);
            if (col.owner) {
                float2 sum{};
#pragma unroll 1
                for (unsigned tx = 0; tx < P::TX; ++tx) {
                    const auto t = s_gt[(f * P::TX + tx) * KH + m];
                    sum.x += t.x;
                    sum.y += t.y;
                }
                a.grad_tab[(plane * a.hr_half + col.v) * KH + m] =
                    col.mirrored ? mirror_tap(sum, m) : sum;
            }
        }
    }
    if (a.grad_lam) {
        converse2d::warp0_finalize_two_sum_f32<P::threads>(
            s_gd_warp, tid,
            &a.grad_lam[((plane / a.channels) * gridDim.x + blockIdx.x) * a.channels + channel]);
    }
}

template <class P, bool Nearest, int KH, bool Refine = false>
#ifdef __CUDA_ARCH__
__global__ void __launch_bounds__(
    P::threads, Refine ? 1 : P::min_blocks(__CUDA_ARCH__, P::template smem_size<Nearest, true>(), 112))
#else
__global__ void __launch_bounds__(P::threads)
#endif
col_alias_train_bwd_kernel(Args a) {
    extern __shared__ __align__(16) unsigned char work[];
    if constexpr (Nearest) {
        if (a.needs_df64 != nullptr) {
            const bool flag = __ldg(a.needs_df64) != 0;
            if constexpr (Refine) { if (!flag) return; }
            else                  { if (flag)  return; }
        }
    }
    using ColF = typename P::ColF;
    using C = typename P::C;
    using Partial = typename P::template Partial<Nearest>;
    static_assert(Nearest || P::height < 512 || P::template smem_size<false, true>() <= 88u * 1024u);
    constexpr float inv_s2 = 1.f / (P::S * P::S);
    const unsigned tid = dx::column_tid<ColF>();
    const unsigned tx = tid % P::TX, f_lane = tid / P::TX;
    const unsigned w0 = blockIdx.x * P::G_, g = f_lane % P::G_;
    const unsigned w = w0 + g;
    const Column col = Column::get<P>(a, w0, f_lane);
    const bool need_kb = a.grad_tab || a.grad_lam;
    const bool lr_owner = f_lane < P::G_;
    const int64_t plane = a.first + blockIdx.y;
    const unsigned channel = plane % a.channels;
    const size_t offset = static_cast<size_t>(blockIdx.y) * P::height * a.pitch;
    auto *u = reinterpret_cast<C *>(a.u) + offset;
    [[maybe_unused]] auto *p_tile = reinterpret_cast<C *>(work + P::template smem_size<Nearest, true>() -
                                         (Nearest ? 0 : P::tile_bytes));
    Tables<P, Nearest, true, KH> tables(work);
    tables.load(a, tid, w0, plane);
    C reg[P::storage];
    if constexpr (!Nearest) {
        if (need_kb) {
            load_column<P>(a, reinterpret_cast<const C *>(a.p) + offset,
                           reg, work, tid, tx, f_lane, w0, col.active);
#pragma unroll
            for (unsigned i = 0; i < P::EPT; ++i)
                p_tile[(tx + i * P::TX) * P::PADF + f_lane] = reg[i];
        }
    }
    load_column<P>(a, u, reg, work, tid, tx, f_lane, w0, col.active);

    auto *parts = reinterpret_cast<Partial *>(work);
    constexpr bool fy_in_prior = P::template fy_in_prior<Nearest>;
    auto *fy = fy_in_prior ? reinterpret_cast<float2 *>(p_tile) + P::F
                           : reinterpret_cast<float2 *>(work + P::template bwd_part_bytes<Nearest>());
    if (need_kb)
        load_observation<P, fy_in_prior>(a, fy, tid, w0);
    // Each lane owns S vertical aliases. Mirrored horizontal aliases were
    // conjugated before the column FFT and are at the same vertical index.
    const float lam_bwd = a.lam[channel];
    [[maybe_unused]] const int64_t table_plane_bwd = a.batch_kernels ? plane : plane % a.channels;
    [[maybe_unused]] const float cancel_thresh_bwd =
        col.active ? tables.template cancel_threshold<Refine>(f_lane, lam_bwd, a.tab_lo != nullptr) : -1.0f;
    if (col.active) {
#pragma unroll
        for (unsigned m = 0; m < P::K_SUB; ++m) {
            Partial part{};
#pragma unroll
            for (unsigned di = 0; di < P::S; ++di) {
                const unsigned i = m + di * P::K_SUB;
                const auto tw = tables.twiddle(tx, i);
                const auto k = tables.template filter_adaptive<Refine>(
                    f_lane, tw, tx + i * P::TX, col, table_plane_bwd, a, cancel_thresh_bwd);
                const float2 gt = make_float2(reg[i].x * a.inv_hw, reg[i].y * a.inv_hw);
                add_product(part.fg, k, gt);
                part.power = fmaf(k.x, k.x, fmaf(k.y, k.y, part.power));
                if constexpr (Nearest) {
                    const auto phi = tables.phi(f_lane, tw);
                    add_product(part.kp, k, phi);
                    add_product(part.pg, conj(phi), gt);
                } else if (need_kb) {
                    const C p = p_tile[(tx + i * P::TX) * P::PADF + f_lane];
                    add_product(part.kp, k, make_float2(p.x, p.y));
                }
            }
            parts[partial_index<P>(m, f_lane, tx)] = part;
        }
    }
    __syncthreads();

    float gd_hi = 0.f, gd_lo = 0.f;
    float2 gt_acc[KH]{};
    if (col.active) {
        const float lam = a.lam[channel];
        const float hr_mult = (col.v == 0u || 2u * col.v == a.Ws) ? 1.f : 2.f;
#pragma unroll
        for (unsigned m = 0; m < P::K_SUB; ++m) {
            const unsigned h = tx + m * P::TX;
            Partial sum{};
#pragma unroll
            for (unsigned dj = 0; dj < P::S; ++dj) {
                const auto part = parts[partial_index<P>(m, dj * P::G_ + g, tx)];
                sum.fg.x += part.fg.x;
                sum.fg.y += part.fg.y;
                sum.power += part.power;
                sum.kp.x += part.kp.x;
                sum.kp.y += part.kp.y;
                if constexpr (Nearest) {
                    sum.pg.x += part.pg.x;
                    sum.pg.y += part.pg.y;
                }
            }
            const float den = fmaf(sum.power, inv_s2, lam);
            const float2 rt = make_float2(sum.fg.x / den, sum.fg.y / den);
            const float2 r_div = make_float2(rt.x * inv_s2, rt.y * inv_s2);
            if (a.gy && lr_owner) {
                float2 gy = rt;
                if constexpr (Nearest) {
                    gy.x += sum.pg.x;
                    gy.y += sum.pg.y;
                    const auto v = dx::cmul(conj(sum.kp), r_div);
                    gy.x -= v.x;
                    gy.y -= v.y;
                }
                a.gy[(static_cast<size_t>(blockIdx.y) * P::H_LR + h) * a.lr_half + w] = gy;
            }

            if (need_kb) {
                const auto y = fy[observation_index<P, fy_in_prior>(h, g)];
                const auto pred = Nearest ? dx::cmul(y, static_cast<float2>(sum.kp)) : static_cast<float2>(sum.kp);
                const float2 q = make_float2(fmaf(-inv_s2, pred.x, y.x) / den,
                                             fmaf(-inv_s2, pred.y, y.y) / den);
                const float gd = -fmaf(rt.x, q.x, rt.y * q.y);
                if (a.grad_lam && lr_owner)
                    converse2d::two_sum_f32(gd_hi, gd_lo,
                                            gd * ((w == 0u || 2u * w == a.W) ? 1.0f : 2.0f));
                if (a.grad_tab && col.owner) {
                    const float2 rm = make_float2(r_div.x * hr_mult, r_div.y * hr_mult);
                    const float power_grad = 2.f * inv_s2 * hr_mult * gd;
#pragma unroll
                    for (unsigned di = 0; di < P::S; ++di) {
                        const unsigned i = m + di * P::K_SUB;
                        const auto tw = tables.twiddle(tx, i);
                        const auto k = tables.template filter_adaptive<Refine>(
                            f_lane, tw, tx + i * P::TX, col, table_plane_bwd, a, cancel_thresh_bwd);
                        float2 p;
                        if constexpr (Nearest) {
                            p = dx::cmul(y, tables.phi(f_lane, tw));
                        } else {
                            const C v = p_tile[(tx + i * P::TX) * P::PADF + f_lane];
                            p = make_float2(v.x, v.y);
                        }
                        const float mult = a.inv_hw * hr_mult;
                        const float2 gm = make_float2(reg[i].x * mult, reg[i].y * mult);
                        auto gk = dx::cmul(conj(gm), q);
                        const auto kp = dx::cmul(conj(p), rm);
                        gk.x = fmaf(power_grad, k.x, gk.x - kp.x);
                        gk.y = fmaf(power_grad, k.y, gk.y - kp.y);
                        accumulate_tap_gradient<KH>(gt_acc, tw, gk.x, gk.y);
                    }
                }
            }
            if constexpr (!Nearest) {
                if (a.need_p) {
#pragma unroll
                    for (unsigned di = 0; di < P::S; ++di) {
                        const unsigned i = m + di * P::K_SUB;
                        const auto k = tables.filter(f_lane, tables.twiddle(tx, i));
                        const auto v = dx::cmul(conj(k), r_div);
                        reg[i] = C{-v.x, -v.y};
                    }
                }
            }
        }
    }

    if (need_kb)
        reduce_gradients<P, KH>(a, work, gt_acc, gd_hi, gd_lo, tid, w0, plane, channel);
    if constexpr (!Nearest) {
        if (a.need_p)
            store_column<P, true>(a, u, reg, work, tid, tx, f_lane, w0);
    }
}

template <unsigned H, unsigned S, unsigned G, unsigned EPT>
using Shape = TrainAlias<dx::AliasColumn<H, S, G, CONVERSE2D_DX_ARCH, EPT>>;

template <class Result, class Visitor>
Result visit_shape(int64_t Hs, int64_t scale, Result fallback, Visitor visit) {
    if (scale == 2) {
        switch (Hs) {
        case 16: return visit(Shape<16, 2, 8, 4>{});
        case 32: return visit(Shape<32, 2, 8, 4>{});
        case 48: return visit(Shape<48, 2, 8, 6>{});
        case 64: return visit(Shape<64, 2, 8, 8>{});
        case 96: return visit(Shape<96, 2, 4, 12>{});
        case 128: return visit(Shape<128, 2, 4, 8>{});
        case 192: return visit(Shape<192, 2, 4, 12>{});
        case 200: return visit(Shape<200, 2, 4, 10>{});
        case 256: return visit(Shape<256, 2, 4, 8>{});
        case 384: return visit(Shape<384, 2, 4, 12>{});
        case 512: return visit(Shape<512, 2, 2, 8>{});
        case 768: return visit(Shape<768, 2, 2, 12>{});
        case 1024: return visit(Shape<1024, 2, 2, 16>{});
        }
    }
    if (scale == 3) {
        switch (Hs) {
        case 27: return visit(Shape<27, 3, 4, 9>{});
        case 30: return visit(Shape<30, 3, 8, 6>{});
        case 48: return visit(Shape<48, 3, 4, 6>{});
        case 96: return visit(Shape<96, 3, 4, 6>{});
        case 108: return visit(Shape<108, 3, 4, 12>{});
        case 144: return visit(Shape<144, 3, 4, 12>{});
        case 192: return visit(Shape<192, 3, 4, 12>{});
        case 288: return visit(Shape<288, 3, 4, 12>{});
        case 300: return visit(Shape<300, 3, 4, 12>{});
        case 384: return visit(Shape<384, 3, 4, 12>{});
        case 576: return visit(Shape<576, 3, 2, 24>{});
        case 768: return visit(Shape<768, 3, 2, 12>{});
        }
    }
    return fallback;
}

template <class P, bool Nearest, bool Backward, int KH, bool Refine = false>
constexpr auto alias_kernel() {
    if constexpr (Backward)
        return col_alias_train_bwd_kernel<P, Nearest, KH, Refine>;
    else
        return col_alias_train_fwd_kernel<P, Nearest, KH, Refine>;
}

template <class Visitor>
cudaError_t visit_mode(int kh, bool nearest, bool backward, Visitor visit) {
    const auto dispatch = [&](auto taps, auto prior) {
        return backward ? visit(taps, prior, std::true_type{})
                        : visit(taps, prior, std::false_type{});
    };
    const auto dispatch_taps = [&](auto taps) {
        return nearest ? dispatch(taps, std::true_type{})
                       : dispatch(taps, std::false_type{});
    };
    switch (kh) {
    case 3: return dispatch_taps(std::integral_constant<int, 3>{});
    case 5: return dispatch_taps(std::integral_constant<int, 5>{});
    case 7: return dispatch_taps(std::integral_constant<int, 7>{});
    default: return cudaErrorInvalidValue;
    }
}
} // namespace

bool dx_col_alias_train_supported(int64_t Hs, int64_t Ws, int64_t scale,
                                  int64_t kh, bool nearest, int dev) {
    if ((scale != 2 && scale != 3) || (kh != 3 && kh != 5 && kh != 7) ||
        Ws < 2 * scale || Ws > INT_MAX - 2 || Ws % scale != 0)
        return false;
    const auto max_smem = static_cast<unsigned>(max_optin_smem_bytes(dev));
    return visit_shape(Hs, scale, false, [=](auto shape) {
        using P = decltype(shape);
        const unsigned bytes = nearest ? P::template smem_size<true, true>()
                                       : P::template smem_size<false, true>();
        return bytes + 1024 <= max_smem;
    });
}

int64_t dx_col_alias_train_groups(int64_t Hs, int64_t W, int64_t scale) {
    return visit_shape(Hs, scale, int64_t{0}, [=](auto shape) {
        return (W / 2 + decltype(shape)::G_) / decltype(shape)::G_;
    });
}

AliasTrainStageAttrs dx_col_alias_train_stage_attrs(int64_t Hs, int64_t scale,
                                                    int kh, bool nearest) {
    AliasTrainStageAttrs out{};
    if ((scale != 2 && scale != 3) || (kh != 3 && kh != 5 && kh != 7))
        return out;
    auto query_one = [&](bool backward) -> KernelStageAttrs {
        KernelStageAttrs a{};
        visit_shape(Hs, scale, 0, [&](auto shape) {
            using P = decltype(shape);
            visit_mode(kh, nearest, backward, [&](auto taps, auto prior, auto pass) {
                constexpr bool N = decltype(prior)::value, B = decltype(pass)::value;
                cudaFuncAttributes fa{};
                const auto kernel = alias_kernel<P, N, B, decltype(taps)::value>();
                if (cudaFuncGetAttributes(&fa, kernel) == cudaSuccess) {
                    a.threads = static_cast<int>(P::threads);
                    a.num_regs = fa.numRegs;
                    a.static_smem = static_cast<int>(fa.sharedSizeBytes);
                    a.dynamic_smem = static_cast<int>(P::template smem_size<N, B>());
                    a.rows_or_cols = static_cast<int>(P::F);
                } else {
                    cudaGetLastError();
                }
                return cudaSuccess;
            });
            return 0;
        });
        return a;
    };
    out.col_fwd = query_one(false);
    out.col_bwd = query_one(true);
    return out;
}

cudaError_t configure_dx_col_alias_train(int64_t Hs, int64_t scale, int kh,
                                       bool nearest, bool backward,
                                       cudaStream_t stream, int dev) {
    return visit_shape(Hs, scale, cudaErrorInvalidValue, [&](auto shape) {
        using P = decltype(shape);
        return visit_mode(kh, nearest, backward, [&](auto taps, auto prior, auto pass) {
            constexpr bool N = decltype(prior)::value, B = decltype(pass)::value;
            constexpr int K = decltype(taps)::value;
            auto err = dx::configure_smem<alias_kernel<P, N, B, K, false>()>(
                P::template smem_size<N, B>(), stream, dev);
            if constexpr (N) {
                if (err == cudaSuccess)
                    err = dx::configure_smem<alias_kernel<P, true, B, K, true>()>(
                        P::template smem_size<true, B>(), stream, dev);
            }
            return err;
        });
    });
}

cudaError_t launch_dx_col_alias_train(const DxColAliasTrainArgs &args, int kh,
                                    bool backward, cudaStream_t stream) {
    const auto Hs = args.H * args.scale, Ws = args.W * args.scale;
    const Args a{static_cast<float2 *>(args.u), static_cast<const float2 *>(args.p),
                 static_cast<const float2 *>(args.fy), static_cast<float2 *>(args.gy),
                 static_cast<const float2 *>(args.tab), static_cast<const float2 *>(args.twid),
                 static_cast<const float2 *>(args.uz), args.lam,
                 static_cast<float2 *>(args.grad_tab_partials), args.grad_lam_partials,
                 args.first, static_cast<unsigned>(args.channels), static_cast<unsigned>(args.W),
                 static_cast<unsigned>(Ws), static_cast<unsigned>(args.W / 2 + 1),
                 static_cast<unsigned>(Ws / 2 + 1),
                 static_cast<unsigned>(converse2d::row_pitch(Ws)),
                 static_cast<float>(1.0 / (static_cast<double>(Hs) * Ws)),
                 static_cast<float>(1.0 / Ws), args.batch_kernels, args.need_p,
                 static_cast<const float2 *>(args.tab_lo),
                 static_cast<const float2 *>(args.twid_lo),
                 static_cast<const int *>(args.needs_df64)};
    return visit_shape(Hs, args.scale, cudaErrorInvalidValue, [&](auto shape) {
        using P = decltype(shape);
        const dim3 grid((a.lr_half + P::G_ - 1) / P::G_, static_cast<unsigned>(args.count));
        return visit_mode(kh, args.uz != nullptr, backward, [&](auto taps, auto prior, auto pass) {
            constexpr bool N = decltype(prior)::value, B = decltype(pass)::value;
            constexpr int K = decltype(taps)::value;
            constexpr unsigned smem = P::template smem_size<N, B>();
            if constexpr (N) {
                if (a.needs_df64 != nullptr) {
                    alias_kernel<P, true, B, K, false>()<<<grid, P::block_dim, smem, stream>>>(a);
                    if (const auto err = cudaGetLastError())
                        return err;
                    alias_kernel<P, true, B, K, true>()<<<grid, P::block_dim, smem, stream>>>(a);
                    return cudaGetLastError();
                }
            }
            alias_kernel<P, N, B, K, false>()<<<grid, P::block_dim, smem, stream>>>(a);
            return cudaGetLastError();
        });
    });
}

} // namespace converse2d::half_training
#else
namespace converse2d::half_training {
bool dx_col_alias_train_supported(int64_t, int64_t, int64_t, int64_t, bool, int) {
    return false;
}
int64_t dx_col_alias_train_groups(int64_t, int64_t, int64_t) { return 0; }
AliasTrainStageAttrs dx_col_alias_train_stage_attrs(int64_t, int64_t, int, bool) {
    return {};
}
cudaError_t configure_dx_col_alias_train(int64_t, int64_t, int, bool, bool,
                                         cudaStream_t, int) {
    return cudaErrorNotSupported;
}
cudaError_t launch_dx_col_alias_train(const DxColAliasTrainArgs &, int, bool,
                                      cudaStream_t) {
    return cudaErrorNotSupported;
}
} // namespace converse2d::half_training
#endif

