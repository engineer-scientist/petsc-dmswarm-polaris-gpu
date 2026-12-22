#!/usr/bin/env python3
import csv
import glob
import os
import re
import sys

logdir = sys.argv[1] if len(sys.argv) > 1 else "/home/sarthaksharma/antigravity/gpu_logs_latest"
summary_path = os.path.join(logdir, "summary.csv")
if not os.path.exists(summary_path):
    print(f"Summary not found at {summary_path}")
    sys.exit(1)

rows = []
with open(summary_path, "r") as f:
    reader = csv.DictReader(f)
    for r in reader:
        tag = r["tag"]
        lf = os.path.join(logdir, f"{tag}.log")
        r["petsc_time_sec"] = ""
        r["gpu_time_sec"] = ""
        r["h2d_count"] = ""
        r["h2d_mb"] = ""
        r["d2h_count"] = ""
        r["d2h_mb"] = ""
        r["migrate_sec"] = ""
        r["locate_sec"] = ""
        r["copy_to_gpu_sec"] = ""
        r["copy_from_gpu_sec"] = ""
        if os.path.exists(lf):
            txt = open(lf, "r", errors="replace").read()
            m = re.search(r"Time \(sec\):\s+([0-9.eE+-]+)", txt)
            if m:
                r["petsc_time_sec"] = m.group(1)
            mg = re.search(r"GPU Time \(sec\):\s+([0-9.eE+-]+)", txt)
            if mg:
                r["gpu_time_sec"] = mg.group(1)
            mc2g = re.search(r"CPU to GPU count.*?:\s+([0-9.eE+-]+).*?size \(MB\).*?([0-9.eE+-]+)", txt, re.S)
            for line in txt.splitlines():
                ls = line.strip()
                if ls.startswith("DMSwarmMigrate "):
                    parts = ls.split()
                    if len(parts) >= 4:
                        r["migrate_sec"] = parts[3]
                elif ls.startswith("DMPlexLocatePoints") or ls.startswith("DMLocatePoints"):
                    parts = ls.split()
                    if len(parts) >= 4:
                        r["locate_sec"] = parts[3]
                elif ls.startswith("DMSwarmCopyToGPU") or ls.startswith("DMSwarmCpyToGPU"):
                    parts = ls.split()
                    if len(parts) >= 4:
                        r["copy_to_gpu_sec"] = parts[3]
                elif ls.startswith("DMSwarmCopyFromGPU") or ls.startswith("DMSwarmCpyFrGPU"):
                    parts = ls.split()
                    if len(parts) >= 4:
                        r["copy_from_gpu_sec"] = parts[3]
        rows.append(r)

out_csv = os.path.join(logdir, "parsed_metrics.csv")
if rows:
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} rows to {out_csv}")
    for r in rows:
        print(f"{r['tag']:26s} N={r['particles']:>10s} petsc_s={r['petsc_time_sec']:>10s} migrate_s={r['migrate_sec']:>10s} locate_s={r['locate_sec']:>10s} rc={r['rc']}")
