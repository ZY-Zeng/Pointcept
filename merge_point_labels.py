# merge_annotations.py
import argparse
from pathlib import Path

def read_txt_lines(fp: Path, encoding_list=("utf-8", "gbk", "latin-1")):
    """
    读取文本文件的所有非空行；尝试多种编码以增强兼容性。
    返回 list[str]
    """
    last_err = None
    for enc in encoding_list:
        try:
            with fp.open("r", encoding=enc, errors="strict") as f:
                # 去掉行末换行并过滤空行
                return [ln.rstrip("\n\r") for ln in f if ln.strip() != ""]
        except Exception as e:
            last_err = e
            continue
    raise RuntimeError(f"Failed to read {fp} with tried encodings. Last error: {last_err}")

def merge_one_child(parent_dir: Path, child_dir: Path, out_root: Path):
    """
    处理单个二级目录（child_dir），将其 Annotations 下所有 txt 合并到
    out_root / f"{parent_dir.name}_{child_dir.name}.txt"
    """
    annotations_dir = child_dir / "Annotations"
    if not annotations_dir.is_dir():
        print(f"[WARN] 跳过：未找到 {annotations_dir}")
        return

    txt_files = sorted([p for p in annotations_dir.glob("*.txt") if p.is_file()])
    if not txt_files:
        print(f"[WARN] 跳过：{annotations_dir} 下没有 .txt 文件")
        return

    # 以文件名（去扩展名）作为标签名称，并按字母序分配 0,1,2,...
    label_names = [p.stem for p in txt_files]
    label_to_id = {name: idx for idx, name in enumerate(label_names)}

    merged_lines = []
    total_count = 0
    for p in txt_files:
        label_name = p.stem
        label_id = label_to_id[label_name]
        lines = read_txt_lines(p)
        # 在每行末尾追加标签 id（空格分隔）
        for ln in lines:
            merged_lines.append(f"{ln} {label_id}")
        c = len(lines)
        total_count += c
        print(f"[INFO] 读取 {p.name} -> 标签 '{label_name}' = {label_id}，行数 {c}")

    out_name = f"{parent_dir.name}_{child_dir.name}.txt"
    out_fp = out_root / out_name
    out_fp.parent.mkdir(parents=True, exist_ok=True)
    with out_fp.open("w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(merged_lines))
        if merged_lines:
            f.write("\n")

    # # 记录标签映射（可选）：在同目录下生成一个说明文件
    # mapping_fp = out_root / f"{parent_dir.name}_{child_dir.name}_label_map.txt"
    # with mapping_fp.open("w", encoding="utf-8") as f:
    #     for name, idx in label_to_id.items():
    #         f.write(f"{idx}\t{name}\n")

    # print(f"[OK] 合并完成：{out_fp}  (总行数 {total_count})")
    # print(f"[OK] 标签映射：{mapping_fp}")

def main():
    parser = argparse.ArgumentParser(
        description="合并二级目录下 Annotations/*.txt，追加标签列并输出到输入路径下。"
    )
    parser.add_argument("input_dir", type=str, help="根路径（例如 data）")
    args = parser.parse_args()

    root = Path(args.input_dir).resolve()
    if not root.is_dir():
        raise SystemExit(f"[ERR] 输入路径不存在或不是文件夹：{root}")

    # 遍历第一层文件夹（如 data/Floor_2）
    first_level_dirs = sorted([p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")])

    if not first_level_dirs:
        print(f"[WARN] {root} 下没有子文件夹。")
        return

    for parent in first_level_dirs:
        # 遍历第二层文件夹（如 data/Floor_2/pcz_1）
        second_level_dirs = sorted([p for p in parent.iterdir() if p.is_dir() and not p.name.startswith(".")])
        if not second_level_dirs:
            print(f"[WARN] 跳过：{parent} 下没有二级子文件夹。")
            continue

        for child in second_level_dirs:
            print(f"[TASK] 处理 {parent.name} / {child.name}")
            merge_one_child(parent, child, out_root=root)

if __name__ == "__main__":
    main()
