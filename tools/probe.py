#!/usr/bin/env python3
"""Describe this machine for a recipe submission: GPUs (NVIDIA / Intel XPU / AMD / Apple), host RAM, free disk and the
storage device behind a models directory (NVMe? rotational? through dm-crypt / LVM / APFS), CPU, kernel. No root needed.
Supports Linux and macOS (Apple Silicon & Intel).

  python3 tools/probe.py --models-dir ~/models --out probe.json
"""
import argparse, json, os, platform, plistlib, re, shutil, subprocess, sys

MAC = sys.platform == "darwin"


def run(cmd, timeout=15):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout
    except Exception:
        return ""


def run_bytes(cmd, timeout=15):
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=timeout)
        return r.stdout if r.returncode == 0 else b""
    except Exception:
        return b""


def parse_vm_stat(text, page_size=None):
    """Parse macOS `vm_stat` output into page counts and page size (bytes)."""
    m_ps = re.search(r"page size of (\d+) bytes", text)
    ps = int(m_ps.group(1)) if m_ps else (page_size or 16384)
    pages = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        num = v.strip().rstrip(".")
        if num.isdigit():
            pages[k.strip()] = int(num)
    return ps, pages


def parse_swapusage(text):
    """Parse `sysctl -n vm.swapusage` (`total = 1024.00M  used = 128.00M ...`) -> (total_bytes, used_bytes)."""
    mult = {"B": 1, "K": 1024, "M": 1024**2, "G": 1024**3, "T": 1024**4}
    out = {}
    for key in ("total", "used"):
        m = re.search(rf"\b{key}\s*=\s*([0-9.]+)\s*([BKMGT]?)", text, re.I)
        if m:
            out[key] = float(m.group(1)) * mult.get(m.group(2).upper(), 1)
    return out.get("total", 0.0), out.get("used", 0.0)


def meminfo_mac():
    total_b = int(run(["sysctl", "-n", "hw.memsize"]).strip() or 0)
    ps_str = run(["sysctl", "-n", "hw.pagesize"]).strip()
    ps, pages = parse_vm_stat(run(["vm_stat"]), int(ps_str) if ps_str.isdigit() else None)
    # Free + inactive + speculative is macOS reclaimable/available RAM (purgeable overlaps active/inactive).
    avail_b = (pages.get("Pages free", 0) + pages.get("Pages inactive", 0) + pages.get("Pages speculative", 0)) * ps
    wired_b = pages.get("Pages wired down", 0) * ps
    comp_b = pages.get("Pages occupied by compressor", 0) * ps
    sw_total, sw_used = parse_swapusage(run(["sysctl", "-n", "vm.swapusage"]))
    return {"total_gb": round(total_b / 1e9, 2), "available_gb": round(avail_b / 1e9, 2),
            "swap_total_gb": round(sw_total / 1e9, 2), "swap_used_gb": round(sw_used / 1e9, 2),
            "wired_gb": round(wired_b / 1e9, 2), "compressed_gb": round(comp_b / 1e9, 2)}


def meminfo():
    if MAC:
        return meminfo_mac()
    m = {}
    for line in open("/proc/meminfo"):
        k, v = line.split(":", 1)
        m[k] = int(v.split()[0]) * 1024
    return {"total_gb": round(m["MemTotal"] / 1e9, 2), "available_gb": round(m["MemAvailable"] / 1e9, 2),
            "swap_total_gb": round(m.get("SwapTotal", 0) / 1e9, 2), "swap_used_gb": round((m.get("SwapTotal", 0) - m.get("SwapFree", 0)) / 1e9, 2)}


def leaf_disks(dev):
    """Follow a block device (dm-crypt, LVM, md) down to its physical disks via /sys/block/*/slaves."""
    name = os.path.basename(os.path.realpath(dev))
    slaves = f"/sys/class/block/{name}/slaves"
    if os.path.isdir(slaves) and os.listdir(slaves):
        out = []
        for s in os.listdir(slaves):
            out += leaf_disks("/dev/" + s)
        return out
    part = f"/sys/class/block/{name}/partition"
    if os.path.exists(part):  # partition -> parent disk
        name = os.path.basename(os.path.dirname(os.path.realpath(f"/sys/class/block/{name}")))
    return [name]


def diskutil_plist(target):
    raw = run_bytes(["diskutil", "info", "-plist", target])
    if not raw:
        return {}
    try:
        return plistlib.loads(raw)
    except Exception:
        return {}


def resolve_mac_disks(vol_plist, lookup):
    """Follow an APFS container / volume plist to its underlying physical whole-disk entries."""
    stores = [s.get("APFSPhysicalStore") for s in (vol_plist.get("APFSPhysicalStores") or []) if s.get("APFSPhysicalStore")]
    targets = stores or [vol_plist.get("ParentWholeDisk") or vol_plist.get("DeviceIdentifier")]
    seen, disks = set(), []
    for t in targets:
        if not t:
            continue
        p = lookup(t) or {}
        whole_id = p.get("ParentWholeDisk") or t
        if whole_id in seen:
            continue
        seen.add(whole_id)
        w = lookup(whole_id) if whole_id != t else p
        w = w or p
        bus = str(w.get("BusProtocol") or vol_plist.get("BusProtocol") or "")
        solid = w.get("SolidState")
        if solid is None:
            solid = vol_plist.get("SolidState")
        is_nvme = (bus in ("Apple Fabric", "NVMe", "PCI-Express") or "nvme" in bus.lower()) and solid is not False
        disks.append({"disk": whole_id, "nvme": bool(is_nvme), "rotational": solid is False,
                      "bus": bus, "model": str(w.get("MediaName") or "").strip()})
    return disks


def storage_mac(path, du):
    df_lines = run(["df", "-P", path]).splitlines()
    dev = df_lines[1].split()[0] if len(df_lines) > 1 and df_lines[1].split() else ""
    vol = diskutil_plist(dev or path)
    fstype = str(vol.get("FilesystemType") or "")
    disks = resolve_mac_disks(vol, diskutil_plist) if vol else []
    shown = "~" + path[len(os.path.expanduser("~")):] if path.startswith(os.path.expanduser("~")) else path
    return {"path": shown, "free_gb": round(du.free / 1e9, 2), "total_gb": round(du.total / 1e9, 2), "device": dev,
            "fstype": fstype, "physical_disks": disks, "all_nvme": bool(disks) and all(d["nvme"] for d in disks)}


def storage(path):
    path = os.path.realpath(os.path.expanduser(path))
    os.makedirs(path, exist_ok=True)
    du = shutil.disk_usage(path)
    if MAC:
        return storage_mac(path, du)
    src = run(["findmnt", "-n", "-o", "SOURCE,FSTYPE", "--target", path]).split()
    dev, fstype = (src + ["", ""])[:2]
    dev = re.sub(r"\[.*\]$", "", dev)  # btrfs subvolume suffix, e.g. /dev/mapper/root[/@home]
    disks = []
    if dev.startswith("/dev/"):
        for d in sorted(set(leaf_disks(dev))):
            rot = open(f"/sys/block/{d}/queue/rotational").read().strip() if os.path.exists(f"/sys/block/{d}/queue/rotational") else "?"
            model = open(f"/sys/block/{d}/device/model").read().strip() if os.path.exists(f"/sys/block/{d}/device/model") else ""
            disks.append({"disk": d, "nvme": d.startswith("nvme"), "rotational": rot == "1", "model": model})
    shown = "~" + path[len(os.path.expanduser("~")):] if path.startswith(os.path.expanduser("~")) else path
    return {"path": shown, "free_gb": round(du.free / 1e9, 2), "total_gb": round(du.total / 1e9, 2), "device": dev,
            "fstype": fstype, "physical_disks": disks, "all_nvme": bool(disks) and all(d["nvme"] for d in disks)}


def parse_ioreg_accelerators(text):
    """Extract model, GPU core count, and live Metal in-use system memory (MiB) from `ioreg -r -c IOAccelerator`."""
    out = []
    for block in re.split(r"(?=^\+-o\s+)", text, flags=re.M):
        if "+-o " not in block:
            continue
        model_m = re.search(r'"model"\s*=\s*"([^"]+)"', block)
        cores_m = re.search(r'"gpu-core-count"\s*=\s*(\d+)', block)
        in_use_m = re.search(r'"In use system memory"=(\d+)', block)
        cls_m = re.search(r'"IOClass"\s*=\s*"([^"]+)"', block)
        out.append({"model": model_m.group(1) if model_m else "",
                    "gpu_cores": int(cores_m.group(1)) if cores_m else None,
                    "vram_used_mib": int(in_use_m.group(1)) // (1024 * 1024) if in_use_m else None,
                    "io_class": cls_m.group(1) if cls_m else ""})
    return out


def parse_vram_str_mib(val):
    m = re.search(r"([0-9.]+)\s*(GB|MB)", str(val or ""), re.I)
    if not m:
        return None
    n = float(m.group(1))
    return int(round(n * 1024)) if m.group(2).upper() == "GB" else int(round(n))


def parse_spdisplays(raw_json, ioreg_accels=None, wired_limit_mb=None, cpu_brand=""):
    """Normalize macOS `system_profiler SPDisplaysDataType -json` entries (never reads monitor serials in spdisplays_ndrvs)."""
    accels = list(ioreg_accels or [])
    items = []
    if raw_json:
        try:
            items = json.loads(raw_json).get("SPDisplaysDataType") or []
        except Exception:
            items = []
    out = []
    for idx, d in enumerate(items):
        raw_vendor = str(d.get("spdisplays_vendor") or "").lower()
        name = str(d.get("sppci_model") or d.get("_name") or "").strip()
        if "apple" in raw_vendor or "apple" in name.lower():
            vendor = "apple"
        elif "amd" in raw_vendor or "ati" in raw_vendor or "1002" in raw_vendor:
            vendor = "amd"
        elif "intel" in raw_vendor or "8086" in raw_vendor:
            vendor = "intel"
        elif "nvidia" in raw_vendor or "10de" in raw_vendor:
            vendor = "nvidia"
        else:
            vendor = raw_vendor.replace("sppci_vendor_", "") or "unknown"
        acc = accels[idx] if idx < len(accels) else {}
        if name in ("", "spdisplays_display"):
            if acc.get("model"):
                name = acc["model"]
            elif cpu_brand.lower().startswith("apple "):
                name = cpu_brand
            if "apple" in name.lower():
                vendor = "apple"
        cores_str = str(d.get("sppci_cores") or "")
        cores = int(cores_str) if cores_str.isdigit() else acc.get("gpu_cores")
        metal = str(d.get("spdisplays_mtlgpufamilysupport") or "").replace("spdisplays_", "") or None
        if vendor == "apple":
            # Apple Silicon unified memory: GPU shares host RAM above (matching unified_memory convention).
            entry = {"vendor": "apple", "index": idx, "name": name, "gpu_cores": cores,
                     "vram_gb": None, "vram_mib": None, "vram_used_mib": acc.get("vram_used_mib"),
                     "unified_memory": True, "metal": metal}
            if wired_limit_mb is not None:
                entry["iogpu_wired_limit_mb"] = wired_limit_mb
            out.append(entry)
        else:
            vram_mib = parse_vram_str_mib(d.get("spdisplays_vram") or d.get("spdisplays_vram_shared"))
            out.append({"vendor": vendor, "index": idx, "name": name,
                        "vram_gb": round(vram_mib / 1024) if vram_mib else None,
                        "vram_mib": vram_mib, "vram_used_mib": acc.get("vram_used_mib"),
                        "unified_memory": bool(d.get("spdisplays_vram_shared") and not d.get("spdisplays_vram")),
                        "metal": metal})
    if not out and accels:
        for idx, acc in enumerate(accels):
            if not acc.get("model"):
                continue
            is_apple = "apple" in acc["model"].lower() or acc.get("io_class", "").startswith("AGX")
            entry = {"vendor": "apple" if is_apple else "unknown", "index": idx, "name": acc["model"],
                     "gpu_cores": acc.get("gpu_cores"), "vram_gb": None, "vram_mib": None,
                     "vram_used_mib": acc.get("vram_used_mib"), "unified_memory": is_apple}
            if is_apple and wired_limit_mb is not None:
                entry["iogpu_wired_limit_mb"] = wired_limit_mb
            out.append(entry)
    return out


def gpus_mac():
    wl_str = run(["sysctl", "-n", "iogpu.wired_limit_mb"]).strip()
    wired_limit = int(wl_str) if wl_str.isdigit() else None
    cpu_brand = run(["sysctl", "-n", "machdep.cpu.brand_string"]).strip()
    accels = parse_ioreg_accelerators(run(["ioreg", "-r", "-c", "IOAccelerator", "-d", "1", "-w", "0"]))
    sp = run(["system_profiler", "SPDisplaysDataType", "-json"])
    return parse_spdisplays(sp, accels, wired_limit, cpu_brand=cpu_brand)


def gpus():
    if MAC:
        return gpus_mac()
    out = []
    q = run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,pci.bus_id,pcie.link.gen.max,pcie.link.width.max,driver_version",
             "--format=csv,noheader,nounits"])
    for line in q.strip().splitlines():
        i, n, mt, mu, bus, gen, wid, drv = [x.strip() for x in line.split(",")]
        mib = lambda v: int(v) if v.isdigit() else None
        # unified-memory GPUs (GB10, RTX Spark N1X) report memory as [N/A]: their memory is the host RAM above
        out.append({"vendor": "nvidia", "index": int(i), "name": n, "vram_gb": mib(mt) and round(mib(mt) / 1024),
                    "vram_mib": mib(mt), "vram_used_mib": mib(mu), "unified_memory": mib(mt) is None, "pci": bus,
                    "pcie_gen_max": gen, "pcie_width_max": wid, "driver": drv})
    x = run(["xpu-smi", "discovery", "-j"])
    if x.strip():
        try:
            for d in json.loads(x).get("device_list", []):
                out.append({"vendor": "intel", "index": d.get("device_id"), "name": d.get("device_name"),
                            "pci": d.get("pci_bdf_address"), "vram_gb": None})
        except Exception:
            pass
    elif os.path.isdir("/sys/class/drm"):
        for c in sorted(os.listdir("/sys/class/drm")):
            p = f"/sys/class/drm/{c}/device/vendor"
            if re.fullmatch(r"card\d+", c) and os.path.exists(p) and open(p).read().strip() == "0x8086":
                lspci = run(["lspci", "-s", os.path.basename(os.path.realpath(f"/sys/class/drm/{c}/device"))]).strip()
                if "VGA" in lspci or "Display" in lspci:
                    out.append({"vendor": "intel", "card": c, "name": lspci.split(": ", 1)[-1], "vram_gb": None})
    r = run(["rocm-smi", "--showproductname", "--showmeminfo", "vram", "--json"])
    if r.strip():
        out.append({"vendor": "amd", "rocm_smi": json.loads(r)})
    return out


def host():
    if MAC:
        ver = run(["sw_vers", "-productVersion"]).strip() or platform.mac_ver()[0]
        bld = run(["sw_vers", "-buildVersion"]).strip()
        os_ver = f"{ver} ({bld})" if bld else ver
        return {"os": "darwin", "os_version": os_ver, "kernel": platform.release(), "arch": platform.machine(),
                "model": run(["sysctl", "-n", "hw.model"]).strip(),
                "cpu": run(["sysctl", "-n", "machdep.cpu.brand_string"]).strip(),
                "cpus": os.cpu_count(),
                "avx512": run(["sysctl", "-n", "hw.optional.avx512f"]).strip() == "1"}
    cpu = run(["lscpu"])
    return {"kernel": platform.release(), "cpu": (re.search(r"Model name:\s*(.*)", cpu) or [None, ""])[1],
            "cpus": os.cpu_count(), "avx512": "avx512f" in open("/proc/cpuinfo").read()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", default="~/models")
    ap.add_argument("--out", default="probe.json")
    a = ap.parse_args()
    res = {"host": host(), "ram": meminfo(), "storage": storage(a.models_dir), "gpus": gpus()}
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
