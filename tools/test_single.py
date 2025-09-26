"""
Main Testing Script (support SingleFileDataset via --input single file)
"""

import os
import numpy as np
from pointcept.engines.defaults import (
    default_argument_parser,
    default_config_parser,
    default_setup,
)
from pointcept.engines.test import TESTERS
from pointcept.engines.launch import launch
from pointcept.datasets import build_dataset


def main_worker(cfg):
    cfg = default_setup(cfg)
    test_cfg = dict(cfg=cfg, **cfg.test)   
    tester = TESTERS.build(test_cfg)
    preds = tester.test()

    # 文件名 (去掉后缀)
    key = list(preds.keys())[0]       # "pcz_9.txt"
    name = os.path.splitext(key)[0]   # "pcz_9"

    # 原始数据
    orginal_dataset = build_dataset(cfg.data.test).get_data(0)
    coords = orginal_dataset["coord"]   # (N,3)
    colors = orginal_dataset["color"]   # (N,3)
    pred   = preds[key].reshape(-1, 1)  # (N,1)

    # 颜色归一化 (0–255 → 0–1)
    if colors.max() > 1.0:
        colors = (colors / 255.0)

    # 确保保存目录存在
    save_dir = os.path.join(cfg.save_path, "ply")
    os.makedirs(save_dir, exist_ok=True)
    save_file = os.path.join(save_dir, f"{name}.ply")

    # 写入 PLY
    with open(save_file, "w") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {coords.shape[0]}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("property int pred\n")
        f.write("end_header\n")
        for i in range(coords.shape[0]):
            x, y, z = coords[i]
            r, g, b = (colors[i] * 255).astype(np.uint8)
            p = int(pred[i])
            f.write(f"{x} {y} {z} {r} {g} {b} {p}\n")

    print(f"保存完成: {save_file}")


def main():
    parser = default_argument_parser()
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="path to a single point cloud file (e.g., mycloud.npy)",
    )
    args = parser.parse_args()

    # 读取 config
    cfg = default_config_parser(args.config_file, args.options)

    # ✅ 如果传入了 --input 文件，就切换成 SingleFileDataset
    if args.input is not None:
        if not os.path.isfile(args.input):
            raise ValueError(f"--input {args.input} must be a valid file")
        cfg.data.test['type']="SingleFileDataset"
        cfg.data.test['file_path']=args.input

    # 启动测试
    launch(
        main_worker,
        num_gpus_per_machine=args.num_gpus,
        num_machines=args.num_machines,
        machine_rank=args.machine_rank,
        dist_url=args.dist_url,
        cfg=(cfg,),
    )


if __name__ == "__main__":
    main()
