#include "../common/spectrum_ops.h"
#include "cache_state.h"
#include "inference.h"
#include <ATen/core/grad_mode.h>
#include <c10/core/InferenceMode.h>
#ifdef CONVERSE2D_WITH_CUDA
#include <c10/cuda/CUDAGraphsC10Utils.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#endif
#include <ATen/ATen.h>
using at::Tensor;
using namespace converse2d::detail;
using namespace converse2d::inference_state;
namespace {
// ATen keeps both derivative paths during training.
Tensor power_spectrum(const Tensor &fb, int64_t w, int64_t s, bool real_fft) {
    auto power = at::real(fb).square() + at::imag(fb).square();
    auto invw = alias_mean(real_fft && s > 1 ? full_spectrum(power, w) : power, s);
    if (real_fft && s > 1)
        invw = invw.slice(-1, 0, w / s / 2 + 1).contiguous();
    return invw;
}
} // namespace

std::pair<Tensor, Tensor> spectrum(const Tensor &source, const Tensor &weight,
                                   int64_t h, int64_t w, int64_t s,
                                   bool real_fft, bool power) {
    // The dispatcher selects real_fft only for inference, including frozen
    // inputs under GradMode. Keep that case's existing ATen arithmetic while
    // reusing its immutable preparation; full-spectrum training never caches.
    bool cacheable = real_fft && !source.is_inference() && source.is_leaf();
    int64_t stream = 0;
#ifdef CONVERSE2D_WITH_CUDA
    if (weight.is_cuda()) {
        stream = c10::cuda::getCurrentCUDAStream(weight.get_device()).id();
        // Captured nodes must own their spectra through the graph memory pool.
        // Never read an evictable eager-cache tensor or publish a graph-private
        // allocation into the global cache, including when warmup hit the
        // cache.
        if (cacheable && !graph_cache_active &&
            c10::cuda::currentStreamCaptureStatusMayInitCtx() !=
                c10::cuda::CaptureStatus::None)
            cacheable = false;
    }
#else
    if (weight.is_cuda())
        cacheable = false;
#endif
    const bool inference = c10::InferenceMode::is_enabled();
    const uint32_t version = cacheable ? source._version() : 0;
    auto &entries = graph_cache_active ? graph_cache : cache;
    if (cacheable) {
        std::lock_guard<std::mutex> lock(cache_mutex);
        for (auto it = entries.begin(); it != entries.end();) {
            if (it->source.is_same(source)) {
                if (it->version != version ||
                    it->data != source.const_data_ptr() ||
                    source.sizes() != at::IntArrayRef(it->sizes) ||
                    source.strides() != at::IntArrayRef(it->strides) ||
                    it->storage_offset != source.storage_offset() ||
                    it->negative != source.is_neg() ||
                    it->conjugate != source.is_conj()) {
                    if (!graph_cache_active)
                        cache_bytes -= it->bytes;
                    it = entries.erase(it);
                    continue;
                }
                if (it->h == h && it->w == w && it->scale == s &&
                    it->stream == stream && it->real_fft == real_fft &&
                    it->inference == inference &&
                    it->fb.device() == weight.device()) {
                    if (power && !it->invw.defined()) {
                        // Prepared by s=1 CUDA inference, which forms |FB|^2
                        // itself; frozen GradMode calls share the entry.
                        it->invw = power_spectrum(it->fb, w, s, real_fft);
                        it->bytes += it->invw.nbytes();
                        if (!graph_cache_active)
                            cache_bytes += it->invw.nbytes();
                    }
                    auto result = std::make_pair(it->fb, it->invw);
                    entries.splice(entries.begin(), entries, it);
                    if (!graph_cache_active) {
                        while (cache.size() > 1 && cache_bytes > CACHE_BYTES_LIMIT) {
                            cache_bytes -= cache.back().bytes;
                            cache.pop_back();
                        }
                    }
                    return result;
                }
            }
            ++it;
        }
    }
    const auto kh = weight.size(2), kw = weight.size(3);
    Tensor otf;
#ifdef CONVERSE2D_WITH_CUDA
    const bool fused_prepare =
        weight.is_cuda() && !at::GradMode::is_enabled() && real_fft;
    if (fused_prepare)
        otf = converse_psf_cuda(weight, h, w);
    else
#endif
    {
        otf = at::constant_pad_nd(weight, {0, w - kw, 0, h - kh}, 0);
        otf = at::roll(otf, {-(kh / 2), -(kw / 2)}, {-2, -1});
    }
    auto fb = real_fft ? at::fft_rfft2(otf) : at::fft_fft2(otf);
    Tensor invw;
#ifdef CONVERSE2D_WITH_CUDA
    // Uncached dynamic kernels form the denominator in the same loop that
    // already reads FB. Cached fixed kernels prepare it only once, unless the
    // caller forms it itself (power=false).
    if (power && !(fused_prepare && !cacheable))
#endif
        invw = power_spectrum(fb, w, s, real_fft);
    if (cacheable) {
        const size_t bytes = fb.nbytes() + (invw.defined() ? invw.nbytes() : 0) +
                             source.nbytes();
        if (graph_cache_active || bytes <= CACHE_BYTES_LIMIT) {
            std::lock_guard<std::mutex> lock(cache_mutex);
            entries.push_front({source, fb, invw, source.const_data_ptr(),
                                version, h, w, s, stream, real_fft, inference,
                                bytes, source.sizes().vec(),
                                source.strides().vec(), source.storage_offset(),
                                source.is_neg(), source.is_conj()});
            if (!graph_cache_active) {
                cache_bytes += bytes;
                while (cache.size() > CACHE_ENTRIES_LIMIT ||
                       cache_bytes > CACHE_BYTES_LIMIT) {
                    cache_bytes -= cache.back().bytes;
                    cache.pop_back();
                }
            }
        }
    }
    return {fb, invw};
}
