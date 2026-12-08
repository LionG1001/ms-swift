"""Archive the 12/06-12/08 campaign output into dated sub-folders inside 20261201/.

Layout after this runs (existing structure is kept, dated folders are added):

  20261201/
    优化实验记录.md                    (unchanged, the continuous log r1-r233, master copy)
    20261206/                          (one per day)
      收获.md                          (what was learned that day, written for this archive)
      优化实验记录_1206.md             (the day's slice of the master log, by heading)
      source/                          (scripts and probes added or changed that day)
      NFS证据索引.md                   (paths of the day's trials on the NFS, not copied)
    20261207/ ...
    20261208/ ...
    归档索引.md                        (which day holds what, with the trial ranges)

Day boundaries are by the "## 12/0N" headings of the master log; the file has no such heading for
12/01-12/05 because those sections are titled by time of day instead, so they stay in the master
log and are not split out.
"""
import os
import re
import shutil

ROOT = r"C:\Users\shanzhiyu\Documents\code\Qwen3-Omni-30B-A3B\20261201"
LOG = os.path.join(ROOT, "优化实验记录.md")
SRC = os.path.join(ROOT, "stage", "source")

# day -> (heading prefix that starts the day, slice file name, trials, title)
DAYS = [
    ("12/06", "优化实验记录_1206.md", "r174–r185, r194–r216", "传输拷贝定位、假 pinned、MFU 分母"),
    ("12/07", "优化实验记录_1207.md", "（机器被占，无 run）", "复盘：撤回“穷尽”，结构账本开工"),
    ("12/08", "优化实验记录_1208.md", "r217–r233", "三个结构族实测、六坐标复盘"),
]

# files under stage/source that belong to each day (by what they were written for)
DAY_FILES = {
    "12/06": [
        "probe_copy_paths.py", "probe_copy_wait_event.py", "probe_event_strict.py",
        "probe_xnode_p2p.py", "probe_peak_gemm.py", "probe_peak_gemm2.py",
        "mfu_two_denominators.py", "qwen_tcp_p2p.py", "qwen_tcp_p2p_r61.py",
        "qwen_gloo_p2p.py", "qwen_ep_sync.py", "qwen_host_lead.py",
    ],
    "12/07": [
        "bound_etp.py",
    ],
    "12/08": [
        "probe_routing_stability.py", "probe_mccl_transport.py", "run_s13.sh",
        "qwen_opt_permute_reuse.py", "launch_pp.sh", "start_sft_node.sh",
    ],
}
# files that several days touched: keep in the first day that used them, list in the others
SHARED = {"launch_pp.sh": ["12/06", "12/07", "12/08"], "qwen_opt_permute_reuse.py": ["12/06", "12/08"]}


def split_log():
    lines = open(LOG, encoding="utf-8").read().splitlines(keepends=True)
    starts = []
    for i, l in enumerate(lines):
        m = re.match(r"^## (12/0[6-9])", l)
        if m:
            starts.append((i, "2026" + m.group(1).replace("/", "")))
    # first day's slice begins at its first heading; each slice ends at the next day's first heading
    bounds = {}
    for k, (i, d) in enumerate(starts):
        end = starts[k + 1][0] if k + 1 < len(starts) else len(lines)
        bounds.setdefault(d, [i, i])[1] = end
    return lines, bounds


def main():
    lines, bounds = split_log()
    index_rows = []
    for day, fname, trials, title in DAYS:
        d = "2026" + day.replace("/", "")       # "12/06" -> "20261206"
        out = os.path.join(ROOT, d)
        os.makedirs(os.path.join(out, "source"), exist_ok=True)
        i0, i1 = bounds[d]
        slice_text = (
            f"# 优化实验记录 — {day} 切片\n\n"
            f"> 从 `../优化实验记录.md` 第 {i0 + 1}–{i1} 行按日期标题切出，主文件为准。当天试验：{trials}。\n\n"
            + "".join(lines[i0:i1])
        )
        with open(os.path.join(out, fname), "w", encoding="utf-8", newline="\n") as fh:
            fh.write(slice_text)
        n_files = 0
        for f in DAY_FILES[day]:
            p = os.path.join(SRC, f)
            if os.path.exists(p):
                shutil.copy2(p, os.path.join(out, "source", f))
                n_files += 1
        index_rows.append((d, title, trials, fname, f"source/{n_files} files", i1 - i0))
    # day table (归档索引.md itself is hand-written and holds the NFS evidence index; the
    # generated table goes to 日期目录清单.md so a rerun never overwrites it)
    with open(os.path.join(ROOT, "日期目录清单.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("# 归档索引 — 按日期子目录\n\n")
        fh.write("`优化实验记录.md` 是 12/01–12/08 的连续主记录（r1–r233），不拆不删。"
                 "12/06 起每天的收获放在同名的日期子目录里，内容按主记录的日期标题切出。\n\n")
        fh.write("| 日期 | 主题 | 试验 | 记录切片 | 脚本 | 切片行数 |\n|---|---|---|---|---|---:|\n")
        for d, title, trials, fname, scripts, n in index_rows:
            fh.write(f"| `{d}/` | {title} | {trials} | `{fname}` | {scripts} | {n} |\n")
        fh.write("\n12/01–12/05 的内容只在主记录里（那几天的标题按时段而非日期命名，没有切出）。\n")
        fh.write("`../MFU优化交付报告.md` 与 `../结构展开账本.md` 是跨天的总结文件，不复制进日期目录。\n")
    for d, title, trials, fname, scripts, n in index_rows:
        print(f"{d}: {n} lines -> {fname}, {scripts}")


if __name__ == "__main__":
    main()
