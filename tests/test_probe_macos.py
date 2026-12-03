import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import make_submission
import probe


SAMPLE_VM_STAT = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                                    24925.
Pages active:                                2275293.
Pages inactive:                              2268410.
Pages speculative:                              5283.
Pages wired down:                             394025.
Pages purgeable:                               45381.
Pages occupied by compressor:                3359940.
"""

SAMPLE_IOREG = """+-o AGXAcceleratorG17X  <class AGXAcceleratorG17X, id 0x100000576>
    {
      "PerformanceStatistics" = {"In use system memory (driver)"=0,"Alloc system memory"=132163108864,"In use system memory"=1651048448}
      "model" = "Apple M5 Max"
      "gpu-core-count" = 40
      "IOClass" = "AGXAcceleratorG17X"
    }
"""

SAMPLE_SPDISPLAYS = json.dumps({
    "SPDisplaysDataType": [
        {
            "_name": "Apple M5 Max",
            "spdisplays_mtlgpufamilysupport": "spdisplays_metal4",
            "spdisplays_vendor": "sppci_vendor_Apple",
            "sppci_cores": "40",
            "sppci_model": "Apple M5 Max",
            "spdisplays_ndrvs": [
                {"_name": "Color LCD", "_spdisplays_display-serial-number": "SHOULD_NOT_APPEAR"}
            ],
        }
    ]
})


class MacOSProbeTests(unittest.TestCase):
    def test_parse_vm_stat(self):
        ps, pages = probe.parse_vm_stat(SAMPLE_VM_STAT)
        self.assertEqual(ps, 16384)
        self.assertEqual(pages["Pages free"], 24925)
        self.assertEqual(pages["Pages inactive"], 2268410)
        self.assertEqual(pages["Pages speculative"], 5283)
        self.assertEqual(pages["Pages wired down"], 394025)
        self.assertEqual(pages["Pages occupied by compressor"], 3359940)

    def test_parse_swapusage(self):
        total, used = probe.parse_swapusage("total = 58368.00M  used = 56742.50M  free = 1625.50M  (encrypted)")
        self.assertAlmostEqual(total / 1e9, 61.20, places=2)
        self.assertAlmostEqual(used / 1e9, 59.50, places=2)
        t0, u0 = probe.parse_swapusage("total = 0.00M  used = 0.00M  free = 0.00M")
        self.assertEqual((t0, u0), (0.0, 0.0))

    def test_parse_ioreg_accelerators(self):
        accels = probe.parse_ioreg_accelerators(SAMPLE_IOREG)
        self.assertEqual(len(accels), 1)
        self.assertEqual(accels[0]["model"], "Apple M5 Max")
        self.assertEqual(accels[0]["gpu_cores"], 40)
        # Must match "In use system memory", not "In use system memory (driver)"=0.
        self.assertEqual(accels[0]["vram_used_mib"], 1574)

    def test_parse_spdisplays_apple_silicon_omits_display_serials(self):
        accels = probe.parse_ioreg_accelerators(SAMPLE_IOREG)
        gpus = probe.parse_spdisplays(SAMPLE_SPDISPLAYS, accels, wired_limit_mb=0)
        self.assertEqual(len(gpus), 1)
        g = gpus[0]
        self.assertEqual(g["vendor"], "apple")
        self.assertEqual(g["name"], "Apple M5 Max")
        self.assertEqual(g["gpu_cores"], 40)
        self.assertTrue(g["unified_memory"])
        self.assertIsNone(g["vram_gb"])
        self.assertEqual(g["vram_used_mib"], 1574)
        self.assertEqual(g["metal"], "metal4")
        self.assertEqual(g["iogpu_wired_limit_mb"], 0)
        self.assertNotIn("SHOULD_NOT_APPEAR", json.dumps(gpus))

    def test_parse_spdisplays_falls_back_to_ioreg_when_empty(self):
        accels = probe.parse_ioreg_accelerators(SAMPLE_IOREG)
        gpus = probe.parse_spdisplays("", accels, wired_limit_mb=0)
        self.assertEqual(len(gpus), 1)
        self.assertEqual(gpus[0]["vendor"], "apple")
        self.assertEqual(gpus[0]["name"], "Apple M5 Max")
        self.assertEqual(gpus[0]["vram_used_mib"], 1574)

    def test_parse_spdisplays_restricted_placeholder_uses_cpu_brand(self):
        restricted = json.dumps({"SPDisplaysDataType": [{"_name": "spdisplays_display", "sppci_device_type": "spdisplays_gpu"}]})
        gpus = probe.parse_spdisplays(restricted, [], wired_limit_mb=0, cpu_brand="Apple M1 Pro")
        self.assertEqual(len(gpus), 1)
        self.assertEqual(gpus[0]["vendor"], "apple")
        self.assertEqual(gpus[0]["name"], "Apple M1 Pro")
        self.assertTrue(gpus[0]["unified_memory"])

    def test_resolve_mac_disks_apfs_internal_and_external_usb(self):
        plists = {
            "disk3s5": {
                "DeviceIdentifier": "disk3s5",
                "FilesystemType": "apfs",
                "APFSPhysicalStores": [{"APFSPhysicalStore": "disk0s2"}],
            },
            "disk0s2": {"DeviceIdentifier": "disk0s2", "ParentWholeDisk": "disk0"},
            "disk0": {
                "DeviceIdentifier": "disk0",
                "BusProtocol": "Apple Fabric",
                "SolidState": True,
                "MediaName": "APPLE SSD AP2048Z",
            },
            "disk5s1": {
                "DeviceIdentifier": "disk5s1",
                "FilesystemType": "apfs",
                "APFSPhysicalStores": [{"APFSPhysicalStore": "disk4s2"}],
            },
            "disk4s2": {"DeviceIdentifier": "disk4s2", "ParentWholeDisk": "disk4"},
            "disk4": {
                "DeviceIdentifier": "disk4",
                "BusProtocol": "USB",
                "SolidState": False,
                "MediaName": "External HDD",
            },
        }
        int_disks = probe.resolve_mac_disks(plists["disk3s5"], plists.get)
        self.assertEqual(len(int_disks), 1)
        self.assertTrue(int_disks[0]["nvme"])
        self.assertFalse(int_disks[0]["rotational"])
        self.assertEqual(int_disks[0]["model"], "APPLE SSD AP2048Z")

        ext_disks = probe.resolve_mac_disks(plists["disk5s1"], plists.get)
        self.assertEqual(len(ext_disks), 1)
        self.assertFalse(ext_disks[0]["nvme"])
        self.assertTrue(ext_disks[0]["rotational"])
        self.assertEqual(ext_disks[0]["bus"], "USB")

    def test_memwatch_csv_compatible_with_make_submission(self):
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as tf:
            tf.write("t,mem_available_gb,swap_used_gb,gpu_used_mib\n")
            tf.write("1796300000,98.40,0.00,1574\n")
            tf.write("1796300001,84.10,0.25,16384\n")
            path = tf.name
        try:
            summary = make_submission.memwatch_summary(path)
            self.assertEqual(summary["samples"], 2)
            self.assertEqual(summary["mem_available_start_gb"], 98.4)
            self.assertEqual(summary["mem_available_min_gb"], 84.1)
            self.assertEqual(summary["host_ram_drop_peak_gb"], 14.3)
            self.assertEqual(summary["swap_used_max_gb"], 0.25)
            self.assertEqual(summary["gpu_used_peak_mib"], 16384.0)
        finally:
            os.unlink(path)


if __name__ == "__main__":
    unittest.main()
