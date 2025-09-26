#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse, os
import numpy as np
import torch
import open3d as o3d

# -----------------------------
# 1) 读取 .py 配置（支持 _base_）
# -----------------------------

def load_cfg(py_cfg_path):
    try:
        from mmengine.config import Config
        cfg = Config.fromfile(py_cfg_path)
        return cfg
    except Exception:
        import importlib.util
        spec = importlib.util.spec_from_file_location("user_cfg_module", py_cfg_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        class SimpleCfg(dict):
            __getattr__ = dict.get

        return SimpleCfg(mod.__dict__)


# --------------------------------
# 2) 构建模型（用你 repo 的 builder）
# --------------------------------

def build_pointcept_model(model_cfg):
    from pointcept.models.builder import build_model
    return build_model(model_cfg)


# ------------------------------------------------
# 3) 读取点云（ply/pcd/npy/txt），输出 xyz, rgb(可为None)
# ------------------------------------------------

def read_point_cloud(path):
    ext = os.path.splitext(path)[-1].lower()

    if ext in [".ply", ".pcd"]:
        pcd = o3d.io.read_point_cloud(path)
        xyz = np.asarray(pcd.points, dtype=np.float32)
        rgb = np.asarray(pcd.colors, dtype=np.float32) if pcd.has_colors() else None
        return xyz, rgb

    elif ext == ".npy":
        arr = np.load(path)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.shape[1] < 3:
            raise ValueError(".npy 需要至少 Nx3 (xyz)")
        xyz = arr[:, :3].astype(np.float32)
        rgb = None
        if arr.shape[1] >= 6:
            rgb = arr[:, 3:6].astype(np.float32)
            if rgb.max() > 1.5:
                rgb = rgb / 255.0
        return xyz, rgb

    elif ext == ".txt":
        arr = np.loadtxt(path)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.shape[1] < 3:
            raise ValueError(".txt 需要至少 Nx3 (xyz)")
        xyz = arr[:, :3].astype(np.float32)
        rgb = None
        if arr.shape[1] >= 6:
            rgb = arr[:, 3:6].astype(np.float32)
            if rgb.max() > 1.5:
                rgb = rgb / 255.0
        return xyz, rgb

    else:
        raise ValueError(f"不支持的格式: {ext}")


# ------------------------------------------------------------------
# 4) 直接复用项目原生 Transform，按照 cfg 的 test 流水线严格执行
# ------------------------------------------------------------------

def import_project_transforms():
    # 常见两个位置；失败就换路径
    try:
        from pointcept.datasets.transform import CenterShift, NormalizeColor, GridSample
        return CenterShift, NormalizeColor, GridSample
    except Exception:
        from pointcept.datasets.transforms import CenterShift, NormalizeColor, GridSample
        return CenterShift, NormalizeColor, GridSample


def build_test_pipeline_from_cfg(cfg):
    CenterShift, NormalizeColor, GridSample = import_project_transforms()
    voxelize = cfg.data["test"]["test_cfg"]["voxelize"]
    grid_size = float(voxelize.get("grid_size", 0.02))
    hash_type = voxelize.get("hash_type", "fnv")
    mode = voxelize.get("mode", "test")
    return_grid_coord = voxelize.get("return_grid_coord", True)
    return_inverse = voxelize.get("return_inverse", False)

    # 严格按 test 语义：CS(z=True) -> NormColor -> GridSample -> CS(z=False)
    pipeline = [
        CenterShift(apply_z=True),
        NormalizeColor(),
        GridSample(
            grid_size=grid_size,
            hash_type=hash_type,
            mode=mode,
            return_grid_coord=return_grid_coord,
            return_inverse=return_inverse,
        ),
        CenterShift(apply_z=False),
    ]
    return pipeline


def run_pipeline(data_dict, pipeline):
    """
    逐个 Transform 执行；任何一步若返回 list，则拍扁为单层 list。
    支持 dict → list、list → list 的往返。
    """
    dd = data_dict
    for t in pipeline:
        if isinstance(dd, list):
            new_list = []
            for x in dd:
                y = t(x)
                if isinstance(y, list):
                    new_list.extend(y)  # 拍扁一层
                else:
                    new_list.append(y)
            dd = new_list
        else:
            y = t(dd)
            if isinstance(y, list):
                dd = []
                for z in y:
                    dd.append(z)
            else:
                dd = y
    return dd


# -----------------------------
# 5) 上色调色板（可视化用）
# -----------------------------

def colorize_labels(labels):
    palette = np.array(
        [
            [0, 114, 189],
            [217, 83, 25],
            [237, 177, 32],
            [126, 47, 142],
            [119, 172, 48],
            [77, 190, 238],
            [162, 20, 47],
            [199, 199, 199],
            [140, 86, 75],
            [148, 103, 189],
            [196, 156, 148],
            [23, 190, 207],
        ],
        dtype=np.float32,
    ) / 255.0
    return palette[labels % len(palette)]


# 将单个 dict → input_dict 的封装

def build_input_from_dict(d):
    xyz_p = d["coord"].astype(np.float32)
    rgb_p = d.get("color", np.zeros_like(xyz_p, dtype=np.float32)).astype(np.float32)
    feat = np.concatenate([xyz_p, rgb_p], axis=1).astype(np.float32)  # (N,6)

    grid_coord = d.get("grid_coord", None)
    assert grid_coord is not None, "pipeline 后应包含 grid_coord（来自 GridSample）"

    # ⭐关键：把体素坐标平移到从 0 开始，避免超大/负坐标导致 spconv 调度失败
    gc = grid_coord.astype(np.int32, copy=True)
    gc -= gc.min(axis=0, keepdims=True)

    N = xyz_p.shape[0]
    assert gc.shape[0] == N, f"grid_coord({gc.shape[0]}) != N({N})"

    inp = {
        "coord": torch.from_numpy(xyz_p).float().contiguous(),
        "feat": torch.from_numpy(feat).float().contiguous(),
        "grid_coord": torch.from_numpy(gc).to(torch.int32).contiguous(),  # int32
        "offset": torch.tensor([N], dtype=torch.int32),  # int32
    }
    return inp, xyz_p


# -------------
# 6) 主流程（去除重复 TTA 逻辑）
# -------------

def main():
    ap = argparse.ArgumentParser("PTv3 单点云推理（严格使用项目原生 Transform；精简 TTA 构造）")
    ap.add_argument("--cfg", required=True, help=".py 配置路径（支持 _base_）")
    ap.add_argument("--ckpt", required=True, help="checkpoint .pth 路径")
    ap.add_argument("--input", required=True, help="点云：.ply/.pcd/.npy/.txt")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--save_pred_ply", default="", help="输出带预测颜色的 .ply（可选）")
    args = ap.parse_args()

    # 1) 配置与模型
    cfg = load_cfg(args.cfg)
    model_cfg = cfg.model if hasattr(cfg, "model") else cfg.get("model", None)
    assert model_cfg is not None, "cfg 里找不到 model 定义"
    model = build_pointcept_model(model_cfg)

    # 2) 加载权重
    ckpt = torch.load(args.ckpt, map_location="cpu")
    state = ckpt.get("state_dict", ckpt.get("model", ckpt))
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(
        f"[load] missing=0, unexpected=0"
        if not missing and not unexpected
        else f"[load] missing={len(missing)}, unexpected={len(unexpected)}"
    )

    # 3) 读取点云 -> 组装 Collect 前的原始字典
    xyz, rgb = read_point_cloud(args.input)
    if xyz.shape[0] < 10:
        raise RuntimeError("点数太少，请检查输入点云")
    if rgb is None:
        rgb = np.zeros_like(xyz, dtype=np.float32)
    elif rgb.max() > 1.0:
        rgb = rgb / 255.0

    data0 = {
        "coord": xyz.astype(np.float32),  # numpy (N,3)
        "color": rgb.astype(np.float32),  # numpy (N,3) in [0,1]
        "offset": np.array([xyz.shape[0]], dtype=np.int32),  # numpy (1,)
    }

    # 4) 严格走 test pipeline（项目原生）
    pipeline = build_test_pipeline_from_cfg(cfg)
    data1 = run_pipeline(data0, pipeline)

    # 5) 体素统计 & 视图/TTA 判定（不再提前构造 input_dict，避免重复）
    def count_unique_vox(d):
        return np.unique(d["grid_coord"], axis=0).shape[0]

    tta_list = None
    if isinstance(data1, list):
        assert len(data1) > 0, "pipeline 输出为空列表"
        tta_list = data1
        uniq_list = [count_unique_vox(d) for d in tta_list]
        uniq_vox = min(uniq_list)
        print(f"[debug] TTA 视图数={len(tta_list)}, unique_voxels(min/med/max)={min(uniq_list)}/{int(np.median(uniq_list))}/{max(uniq_list)}")
    else:
        uniq_vox = count_unique_vox(data1)
        print(f"[debug] points={data1['coord'].shape[0]}, unique_voxels={uniq_vox}")

    min_vox = 128  # 经验阈值
    if uniq_vox < min_vox:
        raise RuntimeError(f"该视图体素过少（{uniq_vox}），请调小 grid_size 或换一朵点云/视图。")

    # 6) 构造 input（仅一次）：单视图或 TTA 串接
    if tta_list is None:
        input_dict, xyz_vis = build_input_from_dict(data1)
    else:
        input_dicts, xyz_cache = [], []
        for d in tta_list:
            ip, xz = build_input_from_dict(d)
            input_dicts.append(ip)
            xyz_cache.append(xz)
        # 拼 batch：coord/feat/grid_coord 直接 cat；offset 做累计和（统一 int32）
        sizes = [ip["offset"].item() for ip in input_dicts]
        offsets = torch.tensor(sizes, dtype=torch.int32).cumsum(0)
        input_dict = {
            "coord": torch.cat([ip["coord"] for ip in input_dicts], dim=0),
            "feat": torch.cat([ip["feat"] for ip in input_dicts], dim=0),
            "grid_coord": torch.cat([ip["grid_coord"] for ip in input_dicts], dim=0).to(torch.int32),
            "offset": offsets,
        }
        xyz_vis = xyz_cache[0]  # 可视化的基准（第一视图）

    # 7) 推理
    use_amp = False
    try:
        use_amp = bool(getattr(cfg, "enable_amp", False))
    except Exception:
        try:
            use_amp = bool(cfg.get("enable_amp", False))
        except Exception:
            pass

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    input_dict = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in input_dict.items()}

    with torch.no_grad():
        gc_np = input_dict["grid_coord"].cpu().numpy()
        spatial_shape = gc_np.max(axis=0) + 1
        print(f"[debug] spatial_shape(z,y,x?) = {spatial_shape.tolist()}")
        out = model(input_dict)

    # 8) 取 logits & TTA 融合（若存在）
    if not isinstance(out, dict):
        logits_all = out
    else:
        logits_all = out.get("seg_logits", None)
        if logits_all is None:
            for k in ["logits", "pred", "cls_logits"]:
                if k in out:
                    logits_all = out[k]
                    break
    assert logits_all is not None, "输出里没有 seg_logits/logits"

    if tta_list is None:
        pred = logits_all.argmax(dim=1).cpu().numpy().astype(np.int32)
    else:
        # 将串接批拆回各视图，再做 [T,N,C] 均值
        offs = input_dict["offset"].cpu().numpy()
        offs = np.concatenate([[0], offs])  # [0, N1, N1+N2, ...]
        chunks = [logits_all[offs[i] : offs[i + 1]] for i in range(len(offs) - 1)]
        if all(c.shape[0] == chunks[0].shape[0] for c in chunks):
            stack = torch.stack(chunks, dim=0)  # [T, N, C]
            logits_mean = stack.mean(dim=0)
            pred = logits_mean.argmax(dim=1).cpu().numpy().astype(np.int32)
        else:
            print("[warn] TTA 各增强点数不一致，退化为第一份。")
            pred = chunks[0].argmax(dim=1).cpu().numpy().astype(np.int32)

    print(f"[done] N={xyz_vis.shape[0]}, C={logits_all.shape[1]}, pred=({pred.min()}~{pred.max()})")

    # 9) 可选保存
    if args.save_pred_ply:
        p = o3d.geometry.PointCloud()
        p.points = o3d.utility.Vector3dVector(xyz_vis.astype(np.float64))
        p.colors = o3d.utility.Vector3dVector(colorize_labels(pred).astype(np.float64))
        ok = o3d.io.write_point_cloud(args.save_pred_ply, p, print_progress=False)
        print(f"[save] {args.save_pred_ply} - {'ok' if ok else 'failed'}")


if __name__ == "__main__":
    main()
