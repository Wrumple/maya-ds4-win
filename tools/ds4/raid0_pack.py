"""Split a maya-ds4 pack's routed expert matrices across two NVMe drives (per-matrix RAID-0).

Because transformer layers execute serially, striping whole shards across two drives still
reads from one drive per layer. Assigning each layer's gate/up matrices (w1, w3: ~65.4% of
expert bytes) to a faster PCIe 4.0 NVMe and its down matrix (w2: ~34.6% of bytes) to a second
NVMe lets both drives stream concurrently on every layer (~6.2-7.8 GB/s combined on SN770 +
970 EVO Plus).

Usage:
    1. Copy the model's expert shards to your fast NVMe and create a directory junction/symlink
       named `fast` inside the model directory pointing to that folder.
    2. Pack the model normally with `tools/ds4/pack_gguf.py`.
    3. Run:
           python tools/ds4/raid0_pack.py --pack <pack_dir> --fast-prefix ../fast/
"""
import argparse
import pathlib


def main() -> None:
    ap = argparse.ArgumentParser(description="Apply per-matrix dual-NVMe RAID-0 to a maya-ds4 pack.")
    ap.add_argument("--pack", required=True, help="Path to the maya-ds4 pack directory (containing ds4.txt and tensors.txt)")
    ap.add_argument("--fast-prefix", default="../fast/", help="Relative path prefix from pack dir to the fast-drive shard twins (default: ../fast/)")
    ap.add_argument("--fast-roles", default="w1,w3", help="Comma-separated expert matrix roles placed on the fast drive (default: w1,w3)")
    args = ap.parse_args()

    pack = pathlib.Path(args.pack).resolve()
    ds4_path = pack / "ds4.txt"
    tensors_path = pack / "tensors.txt"
    if not ds4_path.is_file() or not tensors_path.is_file():
        raise SystemExit(f"Missing ds4.txt or tensors.txt in {pack}")

    fast_roles = {r.strip() for r in args.fast_roles.split(",") if r.strip()}
    prefix = args.fast_prefix.replace("\\", "/")
    if not prefix.endswith("/"):
        prefix += "/"

    ds4_lines = ds4_path.read_text(encoding="utf-8").splitlines()
    tensor_lines = tensors_path.read_text(encoding="utf-8").splitlines()

    files: list[str] = []
    out_ds4: list[str] = []
    file_insert_at = -1
    for line in ds4_lines:
        if line.startswith("file "):
            idx_str, rel = line[5:].split(" ", 1)
            idx = int(idx_str)
            while len(files) <= idx:
                files.append("")
            files[idx] = rel
            file_insert_at = len(out_ds4) + 1
        out_ds4.append(line)

    if file_insert_at < 0:
        raise SystemExit("No `file <idx> <path>` entries found in ds4.txt")

    # Find which shard files hold routed expert matrices for fast_roles.
    fast_map: dict[int, int] = {}
    new_file_lines: list[str] = []
    remapped = 0
    kept = 0
    out_tensors: list[str] = []

    for line in tensor_lines:
        parts = line.split()
        if len(parts) >= 5 and ".ffn.experts." in parts[0]:
            role = parts[0].rsplit(".", 1)[-1]
            if role in fast_roles:
                fidx = int(parts[1])
                orig_rel = files[fidx]
                base = pathlib.PurePosixPath(orig_rel.replace("\\", "/")).name
                fast_rel = prefix + base
                if (pack / fast_rel).is_file():
                    if fidx not in fast_map:
                        new_idx = len(files)
                        files.append(fast_rel)
                        fast_map[fidx] = new_idx
                        new_file_lines.append(f"file {new_idx} {fast_rel}")
                    parts[1] = str(fast_map[fidx])
                    remapped += 1
                    out_tensors.append(" ".join(parts))
                    continue
            kept += 1
        out_tensors.append(line)

    if not new_file_lines:
        raise SystemExit(
            f"No matching twin shards found under {pack / prefix}. "
            "Copy expert GGUF shards to the fast drive and junction/symlink them there first."
        )

    final_ds4 = out_ds4[:file_insert_at] + new_file_lines + out_ds4[file_insert_at:]
    ds4_path.write_text("\n".join(final_ds4) + "\n", encoding="utf-8")
    tensors_path.write_text("\n".join(out_tensors) + "\n", encoding="utf-8")
    print(f"Applied per-matrix RAID-0: added {len(new_file_lines)} fast shard entries, remapped {remapped} expert matrices ({', '.join(sorted(fast_roles))}), kept {kept} on primary shards.")


if __name__ == "__main__":
    main()
