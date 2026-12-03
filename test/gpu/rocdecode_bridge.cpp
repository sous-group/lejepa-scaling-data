// Experiment-only bridge. No software fallback; only 8-bit NV12 is accepted.
// Explicit downloads measure the smallest change to the CPU pipeline.
#include <cstring>
#include <memory>
#include <string>
#include "rocvideodecode/roc_video_dec.h"

static thread_local std::string last_error;
class StrictDecoder : public RocVideoDecoder {
public:
    using RocVideoDecoder::RocVideoDecoder;
    // The sample utility logs parser errors and continues. This benchmark must fail.
    int send(const uint8_t* data, size_t size, int64_t pts) {
        output_frame_cnt_ = output_frame_cnt_ret_ = decoded_pic_cnt_ = 0;
        RocdecSourceDataPacket packet = {};
        packet.payload = data;
        packet.payload_size = size;
        packet.pts = pts;
        packet.flags = ROCDEC_PKT_TIMESTAMP;
        if (!data || !size) packet.flags |= ROCDEC_PKT_ENDOFSTREAM;
        ROCDEC_API_CALL(rocDecParseVideoData(rocdec_parser_, &packet));
        return output_frame_cnt_;
    }
};
struct Decoder {
    std::unique_ptr<StrictDecoder> decoder;
    uint8_t* frame = nullptr;
    int64_t pts = 0;
    OutputSurfaceInfo* info = nullptr;
};
struct DeviceFrame {
    uint8_t* data = nullptr;
    size_t bytes = 0;
    ~DeviceFrame() { if (data) hipFree(data); }
};

extern "C" {
const char* gpu_error() { return last_error.c_str(); }

void* gpu_create(int device, int codec) {
    try {
        auto result = std::make_unique<Decoder>();
        result->decoder = std::make_unique<StrictDecoder>(
            device, OUT_SURFACE_MEM_DEV_INTERNAL,
            static_cast<rocDecVideoCodec>(codec), false);
        return result.release();
    } catch (const std::exception& e) { last_error = e.what(); return nullptr; }
}

int gpu_send(void* handle, const uint8_t* data, size_t size, int64_t pts) {
    try {
        auto* d = static_cast<Decoder*>(handle);
        return d->decoder->send(data, size, pts);
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int gpu_next(void* handle, int64_t* pts, int* width, int* height) {
    try {
        auto* d = static_cast<Decoder*>(handle);
        d->frame = d->decoder->GetFrame(&d->pts);
        if (!d->frame) return 0;
        if (!d->decoder->GetOutputSurfaceInfo(&d->info))
            throw std::runtime_error("missing decoded surface info");
        const auto* s = d->info;
        if (s->bit_depth != 8 || s->surface_format != rocDecVideoSurfaceFormat_NV12)
            throw std::runtime_error("prototype requires 8-bit NV12");
        *pts = d->pts;
        *width = d->decoder->GetWidth();
        *height = d->decoder->GetHeight();
        if ((*width % 2) || (*height % 2) || s->disp_rect.left || s->disp_rect.top)
            throw std::runtime_error("prototype requires even dimensions and zero crop origin");
        return 1;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int gpu_copy(void* handle, uint8_t* destination, size_t capacity) {
    try {
        auto* d = static_cast<Decoder*>(handle);
        const int width = d->decoder->GetWidth(), height = d->decoder->GetHeight();
        if (!d->frame || capacity != static_cast<size_t>(width) * height * 3 / 2)
            throw std::runtime_error("invalid host output buffer");
        const size_t pitch = d->info->output_pitch;
        HIP_API_CALL(hipMemcpy2D(destination, width, d->frame, pitch,
            width, height, hipMemcpyDeviceToHost));
        const uint8_t* uv = d->frame + pitch * d->info->output_vstride;
        HIP_API_CALL(hipMemcpy2D(destination + height * width, width, uv, pitch,
            width, height / 2, hipMemcpyDeviceToHost));
        if (!d->decoder->ReleaseFrame(d->pts))
            throw std::runtime_error("failed to release decoded frame");
        d->frame = nullptr;
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

// Retain a compact device copy while Python applies the original midpoint rule.
// Only the preceding and current frames need to survive; discarded frames never
// cross PCIe. The object remains valid after the decoder has flushed at EOF.
void* gpu_snapshot(void* handle) {
    try {
        auto* d = static_cast<Decoder*>(handle);
        const int width = d->decoder->GetWidth(), height = d->decoder->GetHeight();
        if (!d->frame) throw std::runtime_error("no frame to retain");
        auto frame = std::make_unique<DeviceFrame>();
        frame->bytes = static_cast<size_t>(width) * height * 3 / 2;
        HIP_API_CALL(hipMalloc(reinterpret_cast<void**>(&frame->data), frame->bytes));
        const size_t pitch = d->info->output_pitch;
        HIP_API_CALL(hipMemcpy2D(frame->data, width, d->frame, pitch,
            width, height, hipMemcpyDeviceToDevice));
        HIP_API_CALL(hipMemcpy2D(frame->data + width * height, width,
            d->frame + pitch * d->info->output_vstride, pitch,
            width, height / 2, hipMemcpyDeviceToDevice));
        if (!d->decoder->ReleaseFrame(d->pts))
            throw std::runtime_error("failed to release retained frame");
        d->frame = nullptr;
        return frame.release();
    } catch (const std::exception& e) { last_error = e.what(); return nullptr; }
}

int gpu_download(void* handle, uint8_t* destination, size_t capacity) {
    try {
        auto* f = static_cast<DeviceFrame*>(handle);
        if (capacity != f->bytes) throw std::runtime_error("invalid download size");
        HIP_API_CALL(hipMemcpyDtoH(destination, f->data, capacity));
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}
void gpu_free_frame(void* handle) { delete static_cast<DeviceFrame*>(handle); }

void gpu_destroy(void* handle) { delete static_cast<Decoder*>(handle); }
}
