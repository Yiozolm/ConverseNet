#pragma once
// Alias-Coupled 3-Pass cuFFTDx Column Fusion for s in {2, 3}, supporting both
// explicit prior x0 (alias_column_taps) and implicit nearest-upsampled prior
// (alias_nearest_column_taps).
#include "cufftdx_s1.cuh"

namespace converse2d::dx {

struct Part3 {
    float sr, si, pw;
};
static_assert(sizeof(Part3) == 12);

template <unsigned HS, unsigned SCALE, unsigned G, unsigned ARCH, unsigned EPT>
struct AliasColumn {
    static_assert(SCALE == 2 || SCALE == 3, "supported strides: 2, 3");
    static_assert(HS % SCALE == 0, "HR height must be divisible by stride");
    static constexpr unsigned S = SCALE;
    static constexpr unsigned G_ = G;
    static constexpr unsigned F = SCALE * G;
    static constexpr unsigned H_LR = HS / SCALE;

    using ColF = typename ColumnFFT<HS, EPT, F, ARCH, cufftdx::fft_direction::forward>::type;
    using ColI = typename ColumnFFT<HS, EPT, F, ARCH, cufftdx::fft_direction::inverse>::type;
    using complex_type = typename ColF::value_type;
    static constexpr unsigned height = HS;
    static constexpr unsigned TX = ColF::stride;
    static constexpr dim3 block_dim = ColF::block_dim;
    static_assert(ColI::stride == TX && block_dim.x * block_dim.y == TX * F,
                  "unexpected cuFFTDx block shape");
    static_assert(!ColF::requires_workspace && !ColI::requires_workspace,
                  "Bluestein sizes are not supported");
    static constexpr unsigned threads = TX * F;
    static constexpr unsigned EPT_ = ColF::elements_per_thread;
    static_assert(EPT_ % SCALE == 0 && ColF::stride == TX && ColI::stride == TX,
                  "EPT must be divisible by stride S for in-register vertical alias reduction");
    static constexpr unsigned K_SUB = EPT_ / SCALE;
    static_assert(EPT_ * TX == HS, "twiddle symmetry requires EPT * TX == HS");
    static constexpr unsigned PADF = F + 1;
    static constexpr unsigned tile_bytes = round16(HS * PADF * 8u);
    static constexpr unsigned work_bytes =
        round16(umax(ColF::shared_memory_size, ColI::shared_memory_size));
    static constexpr unsigned PADG = G + 1;
    static constexpr unsigned part_bytes =
        round16(K_SUB * F * TX * static_cast<unsigned>(sizeof(Part3)));
    static constexpr unsigned fy_bytes = round16(H_LR * PADG * 8u);
    static constexpr unsigned stage2_bytes = part_bytes + fy_bytes;
    static constexpr unsigned main_bytes = round16(umax(umax(tile_bytes, work_bytes), stage2_bytes));
    static constexpr unsigned max_kh = 7;
    static constexpr unsigned tap_bytes = round16(F * max_kh * 8u);
    static constexpr unsigned TW_N = (EPT_ % 4 == 0 && HS % 4 == 0) ? HS / 4
                                  : (EPT_ % 2 == 0 && HS % 2 == 0) ? HS / 2 : HS;
    static constexpr unsigned twid_bytes = round16(TW_N * 8u);
    static constexpr unsigned smem_bytes = main_bytes + tap_bytes + twid_bytes;
    static constexpr unsigned uz_bytes = round16(F * 8u);
    static constexpr unsigned nearest_smem_bytes = smem_bytes + uz_bytes;
    static constexpr unsigned storage = umax(ColF::storage_size, ColI::storage_size);
    __host__ __device__ static constexpr unsigned min_blocks_for(unsigned sm_cc) {
        return column_min_blocks(sm_cc, threads, smem_bytes, 56u + 6u * storage);
    }
    static constexpr unsigned MINB = min_blocks_for(ARCH);
    __host__ __device__ static constexpr unsigned nearest_min_blocks_for(unsigned sm_cc) {
        return column_min_blocks(sm_cc, threads, nearest_smem_bytes, 64u + 7u * storage);
    }
    static constexpr unsigned NEAREST_MINB = nearest_min_blocks_for(ARCH);
};

struct AliasColArgs {
    float2 *z;
    const float2 *fy;
    const float2 *tab;
    const float2 *twid;
    const float2 *uz;
    const float *lamv;
    const float2 *fb_exact = nullptr;
    const int *needs_df64 = nullptr;
    unsigned kc = 0;
    unsigned pitch;
    unsigned H, W;
    unsigned lr_half;
    unsigned hr_half;
    unsigned channels;
    unsigned plane_offset;
    float inv_hw;
    bool batch_kernels;
};

template <class P, int KH, bool NEAREST>
__device__ __forceinline__ void alias_load_taps_smem(
    const AliasColArgs &a, float2 *stab, float2 *suz, unsigned tid,
    unsigned gplane, unsigned w0) {
    constexpr unsigned F = P::F, G = P::G_;
    const unsigned Ws = a.W * P::S;
    const unsigned Ws_half = Ws / 2u;
    const bool skip_taps = (a.fb_exact != nullptr) &&
                           (a.needs_df64 == nullptr || __ldg(a.needs_df64) != 0);
    if (tid < F) {
        const unsigned b = tid / G, g = tid - b * G;
        const unsigned w = w0 + g;
        if (w < a.lr_half) {
            const unsigned v_full = w + b * a.W;
            const bool mirrored = v_full > Ws_half;
            const unsigned v_stored = mirrored ? (Ws - v_full) : v_full;
            if constexpr (NEAREST)
                suz[tid] = taps_detail::nearest_horizontal_factor(a.uz, v_stored, mirrored);
            if (!skip_taps) {
                const size_t col = static_cast<size_t>(gplane) * a.hr_half + v_stored;
                float2 sc = __ldg(&a.tab[col * KH]);
                if (mirrored)
                    sc.y = -sc.y;
                stab[tid * KH] = sc;
#pragma unroll
                for (int k = 1; k <= KH / 2; ++k) {
                    float2 ak = __ldg(&a.tab[col * KH + 2 * k - 1]);
                    float2 dk = __ldg(&a.tab[col * KH + 2 * k]);
                    if (mirrored) {
                        ak.y = -ak.y;
                        dk.x = -dk.x;
                    }
                    stab[tid * KH + 2 * k - 1] = ak;
                    stab[tid * KH + 2 * k] = dk;
                }
            }
        }
    }
}

template <class P, int KH, bool NEAREST>
__device__ __forceinline__ void alias_spectral_solve(
    typename P::complex_type (&reg)[P::storage], const float2 *stab, const float2 *stwid,
    const float2 *suz, const float2 *fy_smem, Part3 *part_smem,
    const AliasColArgs &a, unsigned tx, unsigned f_lane, unsigned g_lane,
    unsigned c, bool active, unsigned global_plane, unsigned w0) {
    using C = typename P::complex_type;
    constexpr unsigned HS = P::height, S = P::S, G = P::G_, F = P::F;
    constexpr unsigned EPT = P::ColF::elements_per_thread;
    constexpr unsigned K_SUB = P::K_SUB, PADG = P::PADG;
    float2 fb_reg[EPT];
    float2 fy_reg[NEAREST ? K_SUB : 1];
    if (active) {
        constexpr bool kQuadSym = (EPT % 4u == 0u && HS % 4u == 0u);
        constexpr unsigned Q = kQuadSym ? (EPT / 4u) : 1u;
        float2 tw_store[(NEAREST ? (kQuadSym ? Q : EPT) : 1u)];
        if constexpr (NEAREST) {
            if constexpr (kQuadSym) {
#pragma unroll
                for (unsigned i = 0; i < Q; ++i)
                    tw_store[i] = stwid[tx + i * P::TX];
            } else if constexpr (EPT % 2u == 0u && HS % 2u == 0u) {
                constexpr unsigned H2 = EPT / 2u;
#pragma unroll
                for (unsigned i = 0; i < H2; ++i) {
                    const float2 t0 = stwid[tx + i * P::TX];
                    tw_store[i] = t0;
                    tw_store[i + H2] = make_float2(-t0.x, -t0.y);
                }
            } else {
#pragma unroll
                for (unsigned i = 0; i < EPT; ++i)
                    tw_store[i] = stwid[tx + i * P::TX];
            }
        } else {
            (void)tw_store;
        }
        const bool use_fb = (a.fb_exact != nullptr) &&
                            (a.needs_df64 == nullptr || __ldg(a.needs_df64) != 0);
        if (__builtin_expect(use_fb, 0)) {
            const unsigned b_lane = f_lane / G;
            const unsigned Ws = a.W * S;
            const unsigned Ws_half = Ws / 2u;
            const unsigned v_full = (w0 + g_lane) + b_lane * a.W;
            const bool mirrored = v_full > Ws_half;
            const unsigned v_stored = mirrored ? (Ws - v_full) : v_full;
            const unsigned eff_kc = a.kc > 0u ? a.kc : a.channels;
            const size_t fb_plane =
                (a.batch_kernels ? static_cast<size_t>(global_plane / a.channels) : size_t{0}) * eff_kc +
                (eff_kc == 1u ? size_t{0} : static_cast<size_t>(c));
            const float2 *fb_base = a.fb_exact + fb_plane * HS * a.hr_half + v_stored;
#pragma unroll
            for (unsigned i = 0; i < EPT; ++i) {
                const unsigned u = tx + i * P::TX;
                const unsigned u_m = mirrored ? (u == 0u ? 0u : HS - u) : u;
                float2 k = __ldg(&fb_base[static_cast<size_t>(u_m) * a.hr_half]);
                if (mirrored)
                    k.y = -k.y;
                fb_reg[i] = k;
            }
        } else {
            float2 ctab_local[KH];
#pragma unroll
            for (int k = 0; k < KH; ++k)
                ctab_local[k] = stab[f_lane * KH + k];
            if constexpr (kQuadSym && KH >= 5) {
#pragma unroll
                for (unsigned i = 0; i < Q; ++i) {
                    const float2 t0 = NEAREST ? tw_store[i] : stwid[tx + i * P::TX];
                    taps_detail::eval_taps_quad<KH>(
                        ctab_local, t0,
                        fb_reg[i], fb_reg[i + Q], fb_reg[i + 2u * Q], fb_reg[i + 3u * Q]);
                }
            } else if constexpr (kQuadSym) {
#pragma unroll
                for (unsigned i = 0; i < Q; ++i) {
                    const float2 t0 = NEAREST ? tw_store[i] : stwid[tx + i * P::TX];
                    fb_reg[i] = eval_taps<KH>(ctab_local, t0);
                    fb_reg[i + Q] = eval_taps<KH>(ctab_local, make_float2(t0.y, -t0.x));
                    fb_reg[i + 2u * Q] = eval_taps<KH>(ctab_local, make_float2(-t0.x, -t0.y));
                    fb_reg[i + 3u * Q] = eval_taps<KH>(ctab_local, make_float2(-t0.y, t0.x));
                }
            } else if constexpr (!NEAREST && EPT % 2u == 0u && HS % 2u == 0u) {
                constexpr unsigned H2 = EPT / 2u;
#pragma unroll
                for (unsigned i = 0; i < H2; ++i) {
                    const float2 t0 = stwid[tx + i * P::TX];
                    fb_reg[i] = eval_taps<KH>(ctab_local, t0);
                    fb_reg[i + H2] = eval_taps<KH>(ctab_local, make_float2(-t0.x, -t0.y));
                }
            } else {
#pragma unroll
                for (unsigned i = 0; i < EPT; ++i) {
                    const float2 tw = NEAREST ? tw_store[i] : stwid[tx + i * P::TX];
                    fb_reg[i] = eval_taps<KH>(ctab_local, tw);
                }
            }
        }
#pragma unroll
        for (unsigned m = 0; m < K_SUB; ++m) {
            float sr = 0.f, si = 0.f, pw = 0.f;
            if constexpr (NEAREST) {
                const unsigned h = tx + m * P::TX;
                fy_reg[m] = fy_smem[h * PADG + g_lane];
            }
#pragma unroll
            for (unsigned di = 0; di < S; ++di) {
                const unsigned idx = m + di * K_SUB;
                if constexpr (NEAREST) {
                    const float2 tw_idx = kQuadSym
                        ? taps_detail::quad_rotate_twiddle(tw_store[idx % Q], idx / Q)
                        : tw_store[idx];
                    const auto u = taps_detail::nearest_repeat_factor<S>(tw_idx);
                    const auto p = cmul(fy_reg[m], cmul(u, suz[f_lane]));
                    reg[idx] = C{p.x, p.y};
                }
                const C x0 = reg[idx];
                const float2 fb = fb_reg[idx];
                sr = fmaf(fb.x, x0.x, fmaf(-fb.y, x0.y, sr));
                si = fmaf(fb.x, x0.y, fmaf(fb.y, x0.x, si));
                pw = fmaf(fb.x, fb.x, fmaf(fb.y, fb.y, pw));
            }
            part_smem[(m * F + f_lane) * P::TX + tx] = Part3{sr, si, pw};
        }
    }
    __syncthreads();

    if (active) {
        const float lam = __ldg(a.lamv + c);
        constexpr float s2 = static_cast<float>(S * S);
#pragma unroll
        for (unsigned m = 0; m < K_SUB; ++m) {
            const unsigned h = tx + m * P::TX;
            float total_sr = 0.f, total_si = 0.f, total_pw = 0.f;
#pragma unroll
            for (unsigned dj = 0; dj < S; ++dj) {
                const Part3 p = part_smem[(m * F + (dj * G + g_lane)) * P::TX + tx];
                total_sr += p.sr;
                total_si += p.si;
                total_pw += p.pw;
            }
            const float2 fy = NEAREST ? fy_reg[m] : fy_smem[h * PADG + g_lane];
            const float den = total_pw / s2 + lam;
            const float qr = (fy.x - total_sr / s2) / den;
            const float qi = (fy.y - total_si / s2) / den;
#pragma unroll
            for (unsigned di = 0; di < S; ++di) {
                const unsigned idx = m + di * K_SUB;
                const C x0 = reg[idx];
                const float2 fb = fb_reg[idx];
                const float vr = NEAREST ? fmaf(fb.x, qr, fmaf(fb.y, qi, x0.x))
                                         : x0.x + fmaf(fb.x, qr, fb.y * qi);
                const float vi = NEAREST ? fmaf(fb.x, qi, fmaf(-fb.y, qr, x0.y))
                                         : x0.y + fmaf(fb.x, qi, -fb.y * qr);
                reg[idx] = C{vr * a.inv_hw, vi * a.inv_hw};
            }
        }
    }
    __syncthreads();
}

template <class P, int KH, bool NEAREST>
__device__ __forceinline__ void alias_column_body(const AliasColArgs a, unsigned char *smem) {
    using ColF = typename P::ColF;
    using ColI = typename P::ColI;
    using C = typename P::complex_type;
    constexpr unsigned HS = P::height;
    constexpr unsigned S = P::S;
    constexpr unsigned G = P::G_;
    constexpr unsigned F = P::F;
    constexpr unsigned H = P::H_LR;
    constexpr unsigned PADF = P::PADF;
    constexpr unsigned EPT = ColF::elements_per_thread;
    constexpr unsigned PADG = P::PADG;

    C *tile = reinterpret_cast<C *>(smem);
    float2 *stab = reinterpret_cast<float2 *>(smem + P::main_bytes);
    float2 *stwid = reinterpret_cast<float2 *>(smem + P::main_bytes + P::tap_bytes);
    [[maybe_unused]] float2 *suz = reinterpret_cast<float2 *>(smem + P::smem_bytes);
    Part3 *part_smem = reinterpret_cast<Part3 *>(smem);
    float2 *fy_smem = reinterpret_cast<float2 *>(smem + P::part_bytes);

    const unsigned plane = blockIdx.y;
    const unsigned gplane = a.batch_kernels
                                ? (plane + a.plane_offset)
                                : (plane + a.plane_offset) % a.channels;
    const unsigned c = (plane + a.plane_offset) % a.channels;
    const unsigned w0 = blockIdx.x * G;
    const unsigned Ws = a.W * S;
    const unsigned Ws_half = Ws / 2;
    const unsigned tid = column_tid<ColF>();
    const unsigned tx = tid % P::TX, f_lane = tid / P::TX;

    C *zp = reinterpret_cast<C *>(a.z) + static_cast<size_t>(plane) * HS * a.pitch;
    const float2 *fyp = a.fy + static_cast<size_t>(plane) * H * a.lr_half;

    alias_load_taps_smem<P, KH, NEAREST>(a, stab, suz, tid, gplane, w0);

    for (unsigned e = tid; e < P::TW_N; e += P::threads)
        stwid[e] = __ldg(&a.twid[e]);

    const auto load_fy = [&] {
        for (unsigned e = tid; e < H * G; e += P::threads) {
            const unsigned h = e / G, g = e % G;
            if (w0 + g < a.lr_half)
                fy_smem[h * PADG + g] =
                    __ldg(fyp + static_cast<size_t>(h) * a.lr_half + w0 + g);
        }
    };
    const unsigned g_lane = f_lane % G;
    const bool active = w0 + g_lane < a.lr_half;
    C reg[P::storage];
    if constexpr (NEAREST) {
#pragma unroll
        for (unsigned i = 0; i < EPT; ++i)
            reg[i] = C{0.f, 0.f};
        load_fy();
        __syncthreads();
    } else {
        for (unsigned e = tid; e < HS * F; e += P::threads) {
            const unsigned u = e / F, f = e - u * F;
            const unsigned b = f / G, g = f - b * G;
            const unsigned w = w0 + g;
            if (w < a.lr_half) {
                const unsigned v_full = w + b * a.W;
                const bool mirrored = v_full > Ws_half;
                const unsigned v_stored = mirrored ? (Ws - v_full) : v_full;
                C val = zp[static_cast<size_t>(u) * a.pitch + v_stored];
                if (mirrored)
                    val.y = -val.y;
                tile[u * PADF + f] = val;
            }
        }
        __syncthreads();
        for (unsigned i = 0; i < EPT; ++i)
            reg[i] = active ? tile[(tx + i * P::TX) * PADF + f_lane]
                            : C{0.f, 0.f};
        __syncthreads();
        ColF().execute(reg, smem);
        __syncthreads();
        load_fy();
    }

    alias_spectral_solve<P, KH, NEAREST>(
        reg, stab, stwid, suz, fy_smem, part_smem, a, tx, f_lane, g_lane, c, active,
        plane + a.plane_offset, w0);

    ColI().execute(reg, smem);
    __syncthreads();
    if (active)
        for (unsigned i = 0; i < EPT; ++i)
            tile[(tx + i * P::TX) * PADF + f_lane] = reg[i];
    __syncthreads();

    for (unsigned e = tid; e < HS * F; e += P::threads) {
        const unsigned u = e / F, f = e - u * F;
        const unsigned b = f / G, g = f - b * G;
        const unsigned wg = w0 + g;
        if (wg < a.lr_half) {
            const unsigned v_full = wg + b * a.W;
            const bool mirrored = v_full > Ws_half;
            if (!mirrored || (wg > 0 && 2 * wg < a.W)) {
                const unsigned v_stored = mirrored ? (Ws - v_full) : v_full;
                C val = tile[u * PADF + f];
                if (mirrored)
                    val.y = -val.y;
                zp[static_cast<size_t>(u) * a.pitch + v_stored] = val;
            }
        }
    }
}

template <class P, int KH>
#ifdef __CUDA_ARCH__
__global__ void __launch_bounds__(P::threads, P::min_blocks_for(__CUDA_ARCH__))
#else
__global__ void __launch_bounds__(P::threads, P::MINB)
#endif
    alias_column_taps(const AliasColArgs a) {
    extern __shared__ __align__(16) unsigned char smem[];
    alias_column_body<P, KH, false>(a, smem);
}

template <class P, int KH>
#ifdef __CUDA_ARCH__
__global__ void __launch_bounds__(P::threads, P::nearest_min_blocks_for(__CUDA_ARCH__))
#else
__global__ void __launch_bounds__(P::threads, P::NEAREST_MINB)
#endif
    alias_nearest_column_taps(const AliasColArgs a) {
    extern __shared__ __align__(16) unsigned char smem[];
    alias_column_body<P, KH, true>(a, smem);
}

} // namespace converse2d::dx
