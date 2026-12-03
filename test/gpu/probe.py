"""Query the actual VA-API driver; an encoder name in FFmpeg is not proof."""
import argparse
import ctypes as C
import json
import os
import platform
from pathlib import Path


def probe(device):
    import av
    from av.codec.hwaccel import hwdevices_available

    if device == "auto":
        hip = C.CDLL("libamdhip64.so")
        hip.hipDeviceGetPCIBusId.argtypes = [C.c_void_p, C.c_int, C.c_int]
        hip.hipDeviceGetPCIBusId.restype = C.c_int
        bus = C.create_string_buffer(64)
        status = hip.hipDeviceGetPCIBusId(bus, len(bus), 0)
        if status:
            raise RuntimeError(f"cannot resolve allocated HIP device 0: {status}")
        nodes = [p for p in Path("/sys/class/drm").glob("renderD*")
                 if (p / "device").resolve().name.lower() == bus.value.decode().lower()]
        if len(nodes) != 1:
            raise RuntimeError(f"ambiguous render node for allocated PCI device {bus.value!r}")
        device = "/dev/dri/" + nodes[0].name
    result = {
        "host": platform.node(), "device": device,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "rocr_visible_devices": os.environ.get("ROCR_VISIBLE_DEVICES"),
        "pyav": av.__version__, "pyav_hwdevices": hwdevices_available(),
    }
    va = C.CDLL("libva.so.2")
    drm = C.CDLL("libva-drm.so.2")
    drm.vaGetDisplayDRM.argtypes = [C.c_int]
    drm.vaGetDisplayDRM.restype = C.c_void_p
    for name, args, ret in (
        ("vaInitialize", [C.c_void_p, C.POINTER(C.c_int), C.POINTER(C.c_int)], C.c_int),
        ("vaQueryVendorString", [C.c_void_p], C.c_char_p),
        ("vaMaxNumProfiles", [C.c_void_p], C.c_int),
        ("vaMaxNumEntrypoints", [C.c_void_p], C.c_int),
        ("vaQueryConfigProfiles", [C.c_void_p, C.POINTER(C.c_int), C.POINTER(C.c_int)], C.c_int),
        ("vaQueryConfigEntrypoints", [C.c_void_p, C.c_int, C.POINTER(C.c_int), C.POINTER(C.c_int)], C.c_int),
        ("vaProfileStr", [C.c_int], C.c_char_p),
        ("vaEntrypointStr", [C.c_int], C.c_char_p),
        ("vaTerminate", [C.c_void_p], C.c_int),
    ):
        fn = getattr(va, name)
        fn.argtypes, fn.restype = args, ret

    def check(status):
        if status:
            raise RuntimeError(f"VA-API status {status}")

    fd = os.open(device, os.O_RDWR)
    display = drm.vaGetDisplayDRM(fd)
    initialized = False
    try:
        major, minor = C.c_int(), C.c_int()
        check(va.vaInitialize(display, C.byref(major), C.byref(minor)))
        initialized = True
        result["va_version"] = f"{major.value}.{minor.value}"
        result["vendor"] = va.vaQueryVendorString(display).decode()
        profiles = (C.c_int * va.vaMaxNumProfiles(display))()
        count = C.c_int()
        check(va.vaQueryConfigProfiles(display, profiles, C.byref(count)))
        capabilities = {}
        for profile in profiles[:count.value]:
            entries = (C.c_int * va.vaMaxNumEntrypoints(display))()
            n = C.c_int()
            check(va.vaQueryConfigEntrypoints(display, profile, entries, C.byref(n)))
            capabilities[va.vaProfileStr(profile).decode()] = [
                va.vaEntrypointStr(e).decode() for e in entries[:n.value]
            ]
        result["capabilities"] = capabilities
        result["h264_encode_available"] = any(
            "H264" in profile and any("EncSlice" in entry for entry in entries)
            for profile, entries in capabilities.items()
        )
    finally:
        if initialized:
            va.vaTerminate(display)
        os.close(fd)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = probe(args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
