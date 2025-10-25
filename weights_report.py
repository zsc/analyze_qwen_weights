
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
weights_report.py
-----------------
统计并可视化 Hugging Face 模型（如 Qwen/Qwen2.5-1.5B-Instruct）各层权重分布，输出为一个 HTML。
- 支持两种输入方式：
  1) 直接加载模型（transformers）
  2) 只扫描本地 .safetensors 权重文件（无需构建模型）
- 生成一个包含：
  * 顶部每层 std dev 柱状图
  * 各层权重直方图（小 multiples）
  * 汇总表（计数 / min / max / mean / std / mean|x|）
在 macOS M1 (Apple Silicon) 上可运行（仅做统计，使用 CPU 足够）。

依赖：
  pip install torch transformers plotly safetensors
可选：
  pip install tqdm

用法示例：
  # 方式一：直接给出模型目录或 Hub 名称（已下载本地亦可）
  python weights_report.py --model Qwen/Qwen2.5-1.5B-Instruct --out qwen_weights.html

  # 方式二：只扫描本地 .safetensors（更省内存，不构建模型）
  python weights_report.py --model /path/to/Qwen2.5-1.5B-Instruct --safetensors-only --out qwen_weights.html

  # 指定直方图分箱数、随机采样每个参数的元素数（加速）
  python weights_report.py --model ... --bins 151 --sample-per-param 200_000 --out report.html
"""
import argparse
import os
import re
import math
import json
import glob
from collections import defaultdict, OrderedDict

import numpy as np
import torch

# 尝试导入这些库（在 --safetensors-only 模式下，transformers 可选）
try:
    from transformers import AutoModelForCausalLM, AutoConfig
except Exception:
    AutoModelForCausalLM = None
    AutoConfig = None

try:
    from safetensors.torch import load_file as st_load_file
except Exception:
    st_load_file = None

# Plotly 用于生成 HTML
from plotly.subplots import make_subplots
import plotly.graph_objects as go

try:
    from tqdm import tqdm
except Exception:
    tqdm = lambda x, **kwargs: x  # 无 tqdm 时退化为原生迭代


def infer_layer_index(param_name: str):
    """
    从参数名中推断层号。
    适配常见命名：
      model.layers.0.xxx
      transformer.blocks.12.xxx
      model.h.3.xxx（GPT2 风格）
    返回 int 或 None（None 表示不属于具体层，如嵌入、lm_head 等）
    """
    # 常见模式列表
    patterns = [
        r"(?:^|\.)(?:model\.|transformer\.)?(?:layers|blocks|h)\.(\d+)\.",
        r"(?:^|\.)(?:encoder\.)?(?:layers|blocks|h)\.(\d+)\.",
    ]
    for pat in patterns:
        m = re.search(pat, param_name)
        if m:
            try:
                return int(m.group(1))
            except Exception:
                pass
    return None


def should_include(name: str, only_weight: bool, include_bias: bool, include_regex: str, exclude_regex: str):
    # 只看权重
    if only_weight and "weight" not in name:
        return False
    # 排除 bias（除非指定包含）
    if (not include_bias) and ("bias" in name):
        return False
    if include_regex and not re.search(include_regex, name):
        return False
    if exclude_regex and re.search(exclude_regex, name):
        return False
    return True


def torch_tensor_to_1d_cpu_float(t: torch.Tensor, sample_limit: int = None) -> torch.Tensor:
    """拉平到 1D，转为 CPU float32，并可对元素进行随机采样（上限 sample_limit）。"""
    if t.is_sparse:
        t = t.to_dense()
    t = t.detach()
    if t.device.type != "cpu":
        t = t.to("cpu")
    t = t.to(torch.float32).view(-1)
    if sample_limit is not None and t.numel() > sample_limit:
        # 固定随机种子使可重复（可换用真正随机，如 torch.randint）
        idx = torch.randperm(t.numel())[:sample_limit]
        t = t.index_select(0, idx)
    return t


def first_pass_global_range_from_model(model, args):
    gmin, gmax, total_elems = float("inf"), -float("inf"), 0
    for name, p in tqdm(model.named_parameters(), desc="Pass 1/2 (global min/max via model)"):
        if not should_include(name, args.only_weight, args.include_bias, args.regex, args.exclude_regex):
            continue
        x = torch_tensor_to_1d_cpu_float(p, args.sample_per_param)
        if x.numel() == 0:
            continue
        mn = x.min().item()
        mx = x.max().item()
        if mn < gmin:
            gmin = mn
        if mx > gmax:
            gmax = mx
        total_elems += x.numel()
    if not np.isfinite(gmin) or not np.isfinite(gmax) or gmin == gmax:
        # 回退范围
        gmin, gmax = -1.0, 1.0
    return gmin, gmax, total_elems


def second_pass_hist_from_model(model, args, gmin, gmax):
    """第二遍扫描：从模型计算每层的多个直方图。"""
    bin_sizes = sorted(list(set([args.bins] + [21, 51, 101, 151, 201, 301, 501])))
    layer_data = defaultdict(lambda: {
        "histograms": {n: np.zeros(n, dtype=np.int64) for n in bin_sizes},
        "count": 0,
        "sum": 0.0,
        "sum_sq": 0.0,
        "sum_abs": 0.0,
        "min": float("inf"),
        "max": -float("inf"),
        "params": []
    })
    for name, p in tqdm(model.named_parameters(), desc="Pass 2/2 (per-layer hist via model)"):
        if not should_include(name, args.only_weight, args.include_bias, args.regex, args.exclude_regex):
            continue
        layer_idx = infer_layer_index(name)
        key = f"layer_{layer_idx}" if layer_idx is not None else "others"
        x = torch_tensor_to_1d_cpu_float(p, args.sample_per_param)
        if x.numel() == 0:
            continue
        ld = layer_data[key]
        ld["count"] += x.numel()
        ld["sum"] += x.sum().item()
        ld["sum_sq"] += (x * x).sum().item()
        ld["sum_abs"] += x.abs().sum().item()
        mn = x.min().item()
        mx = x.max().item()
        if mn < ld["min"]:
            ld["min"] = mn
        if mx > ld["max"]:
            ld["max"] = mx
        ld["params"].append(name)

        # 为每个预设的 bin 数量计算直方图
        for n_bins in bin_sizes:
            counts = torch.histc(x, bins=n_bins, min=gmin, max=gmax)
            ld["histograms"][n_bins] += counts.numpy().astype(np.int64)

    return layer_data, bin_sizes


def first_pass_global_range_from_safetensors(model_dir: str, args):
    if st_load_file is None:
        raise RuntimeError("需要安装 safetensors：pip install safetensors")
    files = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
    if not files:
        raise FileNotFoundError(f"未在 {model_dir} 找到 .safetensors 文件")
    gmin, gmax, total_elems = float("inf"), -float("inf"), 0
    for f in tqdm(files, desc="Pass 1/2 (global min/max via safetensors)"):
        sd = st_load_file(f, device="cpu")  # 不加载到 GPU/MPS
        for name, t in sd.items():
            if not should_include(name, args.only_weight, args.include_bias, args.regex, args.exclude_regex):
                continue
            x = torch_tensor_to_1d_cpu_float(t, args.sample_per_param)
            if x.numel() == 0:
                continue
            mn = x.min().item()
            mx = x.max().item()
            if mn < gmin:
                gmin = mn
            if mx > gmax:
                gmax = mx
            total_elems += x.numel()
        del sd
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    if not np.isfinite(gmin) or not np.isfinite(gmax) or gmin == gmax:
        gmin, gmax = -1.0, 1.0
    return gmin, gmax, total_elems, files


def second_pass_hist_from_safetensors(files, args, gmin, gmax):
    """第二遍扫描：从 safetensors 计算每层的多个直方图。"""
    bin_sizes = sorted(list(set([args.bins] + [21, 51, 101, 151, 201, 301, 501])))
    layer_data = defaultdict(lambda: {
        "histograms": {n: np.zeros(n, dtype=np.int64) for n in bin_sizes},
        "count": 0,
        "sum": 0.0,
        "sum_sq": 0.0,
        "sum_abs": 0.0,
        "min": float("inf"),
        "max": -float("inf"),
        "params": []
    })
    for f in tqdm(files, desc="Pass 2/2 (per-layer hist via safetensors)"):
        sd = st_load_file(f, device="cpu")
        for name, t in sd.items():
            if not should_include(name, args.only_weight, args.include_bias, args.regex, args.exclude_regex):
                continue
            layer_idx = infer_layer_index(name)
            key = f"layer_{layer_idx}" if layer_idx is not None else "others"
            x = torch_tensor_to_1d_cpu_float(t, args.sample_per_param)
            if x.numel() == 0:
                continue
            ld = layer_data[key]
            ld["count"] += x.numel()
            ld["sum"] += x.sum().item()
            ld["sum_sq"] += (x * x).sum().item()
            ld["sum_abs"] += x.abs().sum().item()
            mn = x.min().item()
            mx = x.max().item()
            if mn < ld["min"]:
                ld["min"] = mn
            if mx > ld["max"]:
                ld["max"] = mx
            ld["params"].append(name)

            for n_bins in bin_sizes:
                counts = torch.histc(x, bins=n_bins, min=gmin, max=gmax)
                ld["histograms"][n_bins] += counts.numpy().astype(np.int64)
        del sd
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    return layer_data, bin_sizes


def build_fig_and_html(layer_data: dict, gmin: float, gmax: float, out_html: str, bins: int, title: str, bin_sizes: list):
    # 排序层：layer_0..N，再 others
    keys_layers = sorted([k for k in layer_data.keys() if k.startswith("layer_")],
                         key=lambda s: int(s.split("_")[1]))
    if "others" in layer_data:
        keys_layers += ["others"]

    # 计算统计信息
    summary = []
    for k in keys_layers:
        ld = layer_data[k]
        cnt = max(ld["count"], 1)
        mean = ld["sum"] / cnt
        var = ld["sum_sq"] / cnt - mean * mean
        var = max(var, 0.0)
        std = math.sqrt(var)
        mean_abs = ld["sum_abs"] / cnt
        ld["mean"] = mean
        ld["std"] = std
        ld["mean_abs"] = mean_abs
        summary.append([k, ld["count"], ld["min"], ld["max"], mean, std, mean_abs])

    # 构建 subplots：第一行是 std 柱状图；中间若干行是每层直方图；最后一行是 table
    cols = 4
    hist_panels = len(keys_layers)
    hist_rows = int(math.ceil(hist_panels / cols))
    total_rows = 1 + hist_rows + 1  # 顶部条形 + 直方图网格 + 表格

    specs = [[{"type": "bar", "colspan": cols}] + [None] * (cols - 1)]
    for _ in range(hist_rows):
        specs.append([{"type": "scatter"}] * cols)
    specs.append([{"type": "table", "colspan": cols}] + [None] * (cols - 1))

    subplot_titles = ["Per-layer Std Dev"] + keys_layers + ["Summary"]
    fig = make_subplots(rows=total_rows, cols=cols, specs=specs, subplot_titles=subplot_titles)

    # Row 1: std 柱状图
    x_std = list(range(len(keys_layers)))
    y_std = [layer_data[k]["std"] for k in keys_layers]
    fig.add_trace(go.Bar(x=x_std, y=y_std, hovertext=keys_layers, name="std"), row=1, col=1)
    fig.update_xaxes(title_text="Layer index (others at end)", row=1, col=1)
    fig.update_yaxes(title_text="Std Dev", row=1, col=1)

    # 直方图（各层一个 subplot, 每个 subplot 包含多个 trace，对应不同 bin 数）
    hist_traces_start_idx = len(fig.data)
    for i, k in enumerate(keys_layers):
        row = 2 + (i // cols)
        col = 1 + (i % cols)
        for n_bins in bin_sizes:
            bin_edges = np.linspace(gmin, gmax, n_bins + 1)
            bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
            counts = layer_data[k]["histograms"][n_bins].astype(np.float64)
            total = counts.sum()
            density = counts / total if total > 0 else counts
            fig.add_trace(
                go.Scatter(
                    x=bin_centers,
                    y=density,
                    mode="lines",
                    name=f"{k}_{n_bins}bins",
                    visible=(n_bins == bins),  # 仅默认 bin 数的 trace 可见
                    showlegend=False,
                    hovertemplate="x=%%{x:.5f}<br>density=%%{y:.6f}<extra>%s</extra>" % f"{k} ({n_bins} bins)"
                ),
                row=row, col=col
            )
        fig.update_xaxes(title_text="Value", row=row, col=col)
        fig.update_yaxes(title_text="Density", row=row, col=col)
    num_hist_traces = len(fig.data) - hist_traces_start_idx

    # 最后一行：Summary 表格
    header = ["Layer", "Count", "Min", "Max", "Mean", "Std", "Mean|x|"]
    def fmt(v):
        if isinstance(v, (int, np.integer)): return str(v)
        try: return f"{float(v):.6g}"
        except Exception: return str(v)
    table_cells = list(map(list, zip(*[[fmt(v) for v in row] for row in summary])))
    fig.add_trace(
        go.Table(header=dict(values=header, align="left"), cells=dict(values=table_cells, align="left")),
        row=total_rows, col=1
    )

    # 添加用于控制 bin 数量的 slider
    try:
        active_slider_idx = bin_sizes.index(bins)
    except ValueError:
        active_slider_idx = 0
    
    sliders = [dict(
        active=active_slider_idx,
        currentvalue={"prefix": "Number of Bins: "},
        pad={"t": 60},
        steps=[]
    )]
    for n_bins_target in bin_sizes:
        visibility_mask = []
        for i in range(len(keys_layers)):
            for n_bins_current in bin_sizes:
                visibility_mask.append(n_bins_current == n_bins_target)
        
        sliders[0]["steps"].append(dict(
            label=str(n_bins_target),
            method='restyle',
            args=['visible', visibility_mask, list(range(hist_traces_start_idx, hist_traces_start_idx + num_hist_traces))]
        ))

    fig.update_layout(
        title=title,
        height=350 * total_rows,
        bargap=0.2,
        sliders=sliders
    )
    fig.write_html(out_html, include_plotlyjs="cdn", full_html=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description="统计 HF 模型（如 Qwen2.5）各层权重分布并输出 HTML")
    parser.add_argument("--model", required=True, help="本地模型目录或 Hub 名称（e.g. Qwen/Qwen2.5-1.5B-Instruct）")
    parser.add_argument("--out", default="weights_report.html", help="输出 HTML 路径")
    parser.add_argument("--bins", type=int, default=101, help="直方图分箱数")
    parser.add_argument("--sample-per-param", type=int, default=None,
                        help="每个参数张量最多随机采样的元素数（可显著加速并降低内存；默认全量）")

    parser.add_argument("--safetensors-only", action="store_true",
                        help="不加载模型，只扫描目录下的 .safetensors 权重文件")
    parser.add_argument("--only-weight", action="store_true", default=True,
                        help="只统计包含 'weight' 的参数（默认开启）")
    parser.add_argument("--include-bias", action="store_true", help="将 bias 也纳入统计")
    parser.add_argument("--regex", type=str, default=None, help="仅统计匹配该正则的参数名")
    parser.add_argument("--exclude-regex", type=str, default=None, help="排除匹配该正则的参数名")

    # 仅当使用 transformers 加载模型时生效
    parser.add_argument("--device-map", type=str, default="cpu", help="模型加载设备映射（建议 cpu 做统计）")
    parser.add_argument("--torch-dtype", type=str, default="auto", help="auto / float16 / bfloat16 / float32 ...")
    parser.add_argument("--trust-remote-code", action="store_true", default=True,
                        help="对部分模型（如 Qwen）需要启用")

    args = parser.parse_args()

    # 处理 torch dtype 字符串
    dtype_map = {
        "auto": "auto",
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32
    }
    torch_dtype = dtype_map.get(str(args.torch_dtype).lower(), "auto")

    # 关闭梯度计算
    torch.set_grad_enabled(False)

    title = f"Weights distribution report: {args.model}"
    if args.safetensors_only:
        # 直接读 .safetensors
        gmin, gmax, total, files = first_pass_global_range_from_safetensors(args.model, args)
        layer_data, bin_sizes = second_pass_hist_from_safetensors(files, args, gmin, gmax)
        summary = build_fig_and_html(layer_data, gmin, gmax, args.out, args.bins, title, bin_sizes)
    else:
        # 使用 transformers 加载模型
        if AutoModelForCausalLM is None:
            raise RuntimeError("未安装 transformers；或使用 --safetensors-only 模式。")
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            torch_dtype=torch_dtype if torch_dtype != "auto" else "auto",
            device_map=args.device_map,
            low_cpu_mem_usage=True,
            trust_remote_code=args.trust_remote_code
        )
        model.eval()
        gmin, gmax, total = first_pass_global_range_from_model(model, args)
        layer_data, bin_sizes = second_pass_hist_from_model(model, args, gmin, gmax)
        summary = build_fig_and_html(layer_data, gmin, gmax, args.out, args.bins, title, bin_sizes)

    # 同时导出一份 JSON 概要（方便后续处理）
    json_out = os.path.splitext(args.out)[0] + ".summary.json"
    # 将 numpy.int64 等转换为原生类型
    def to_py(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        return obj

    export = {
        "model": args.model,
        "bins": args.bins,
        "out_html": os.path.abspath(args.out),
        "summary_rows": [[to_py(v) for v in row] for row in summary]
    }
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(export, f, ensure_ascii=False, indent=2)

    print(f"[OK] HTML: {os.path.abspath(args.out)}")
    print(f"[OK] JSON: {os.path.abspath(json_out)}")
    print("小贴士：HTML 顶部柱状图显示各层 std，下面每个小图是对应层的权重密度曲线；最下方为统计表。")


if __name__ == "__main__":
    main()
