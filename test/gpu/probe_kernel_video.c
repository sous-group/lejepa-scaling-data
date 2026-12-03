// Read-only AMDGPU_INFO_VIDEO_CAPS query, independent of Mesa/FFmpeg/PyAV.
#include <drm/amdgpu_drm.h>
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <sys/ioctl.h>
#include <unistd.h>

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s /dev/dri/renderD...\n", argv[0]);
        return 2;
    }
    int fd = open(argv[1], O_RDWR | O_CLOEXEC);
    if (fd < 0) { perror("open"); return 1; }
    const char *names[] = {"mpeg2", "mpeg4", "vc1", "h264", "hevc", "jpeg", "vp9", "av1"};
    printf("{");
    for (unsigned type = 0; type < 2; ++type) {
        struct drm_amdgpu_info_video_caps caps = {0};
        struct drm_amdgpu_info request = {0};
        request.return_pointer = (uintptr_t)&caps;
        request.return_size = sizeof(caps);
        request.query = AMDGPU_INFO_VIDEO_CAPS;
        request.video_cap.type = type;
        int result = ioctl(fd, DRM_IOCTL_AMDGPU_INFO, &request);
        printf("%s\"%s\":{\"query_errno\":%d,\"codecs\":{",
               type ? "," : "", type ? "encode" : "decode", result < 0 ? errno : 0);
        for (unsigned i = 0; i < AMDGPU_INFO_VIDEO_CAPS_CODEC_IDX_COUNT; ++i) {
            printf("%s\"%s\":{\"valid\":%u,\"max_width\":%u,\"max_height\":%u}",
                   i ? "," : "", names[i], caps.codec_info[i].valid,
                   caps.codec_info[i].max_width, caps.codec_info[i].max_height);
        }
        printf("}}");
    }
    printf("}\n");
    close(fd);
    return 0;
}
