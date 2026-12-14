'''
Author: WANG Maonan
Description: 按【路口信号控制下的容量】自动重设某个路口的 5 个 pattern 车流.

做法 (与 scripts/analyze_flow_capacity.py 同一套容量模型):
  * 目标: 每个 pattern 的峰值路口饱和度 X=Y/Y_max 命中一个统一的"难度阶梯", 既不过饱和
    (所有方向堵死), 也保留区分度.
        low ~0.35 | fluctuating ~0.55 | random ~0.68 | high ~0.72 | increasing ~0.72
  * low/fluctuating/high/random: 保留原有【时间形状与方向占比】, 只整体缩放幅度命中目标 X
    (X 随总流量线性变化, 等比缩放即可).
  * increasing_demand: 重塑为【主干道结构】—— 主干道进口递增到满负荷, 支路≈主干道的 ~40%,
    再整体缩放到目标 X. 主干道 = 信号里"可同时放行的最大相位"所服务的进口(通常是双向直行).
  * 写回 generate_routes.py, 重新生成 route, 迭代测量并微调缩放, 直到命中 X 阶梯.

用法:
    conda run -n tshub python scripts/redesign_flows.py --junction junction_scenarios/Beijing_Beihuan
    conda run -n tshub python scripts/redesign_flows.py --all      # 处理除 France_Massy 外全部
'''
import os
import re
import ast
import sys
import glob
import argparse
import subprocess

import sumolib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_flow_capacity import (build_signal_model, count_movements,
                                   compute_Y_series, Y_MAX)

INTERVAL = [2, 2, 2, 2, 2]
TARGET_X = {
    'low_density': 0.35,
    'fluctuating_commuter': 0.55,
    'random_perturbation': 0.68,
    'high_density': 0.72,
    'increasing_demand': 0.72,
}
# increasing 的主/支路相对形状 (末段 side≈main 的 40%)
INC_MAIN_SHAPE = [0.45, 0.60, 0.75, 0.90, 1.00]
INC_SIDE_SHAPE = [0.20, 0.28, 0.32, 0.36, 0.40]
TOL = 0.05          # 命中容差
MAX_ITER = 8


# ---------------------------------------------------------------- IO helpers
def read_source(gr_path):
    with open(gr_path, encoding='utf-8') as f:
        return f.read()


def parse_configs(src):
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == 'traffic_flow_configs':
                    return ast.literal_eval(node.value)
    raise SystemExit("找不到 traffic_flow_configs")


def parse_net_rel(src):
    m = re.search(r'networks/\w+\.net\.xml', src)
    return m.group(0) if m else 'networks/normal.net.xml'


def format_configs(configs):
    order = ['low_density', 'fluctuating_commuter', 'high_density',
             'random_perturbation', 'increasing_demand']
    labels = {
        'low_density': '1. 稳定低密度 (X~0.35)',
        'fluctuating_commuter': '2. 波动通勤 (时段错峰, X~0.55)',
        'high_density': '3. 饱和高密度 (最难但可解, X~0.72)',
        'random_perturbation': '4. 随机扰动 (随机尖峰, X~0.68)',
        'increasing_demand': '5. 递增需求 (主干道主导+递增, 支路≈主向40%)',
    }
    lines = ['traffic_flow_configs = {']
    for pat in order:
        if pat not in configs:
            continue
        lines.append(f'    # {labels.get(pat, pat)}')
        lines.append(f'    "{pat}": {{')
        for edge, arr in configs[pat].items():
            lines.append(f"        '{edge}': {list(arr)},")
        lines.append('    },')
        lines.append('')
    lines.append('}')
    return '\n'.join(lines)


def write_block(gr_path, configs):
    src = read_source(gr_path)
    new = format_configs(configs)
    src2, n = re.subn(r'traffic_flow_configs = \{.*?\n\}', new, src,
                      count=1, flags=re.S)
    if n != 1:
        raise SystemExit(f"无法替换 config 块: {gr_path}")
    with open(gr_path, 'w', encoding='utf-8') as f:
        f.write(src2)


def regenerate(gr_path):
    r = subprocess.run([sys.executable, gr_path],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"生成 route 失败:\n{r.stderr[-2000:]}")


# ---------------------------------------------------------------- capacity
def peak_X(net, M, route_file):
    mv, _ec, _ = count_movements(route_file, INTERVAL)
    Ys = compute_Y_series(net, M, mv, INTERVAL)
    return max(Ys) / Y_MAX if Ys else 0.0


def detect_main_approaches(net, M, approaches):
    """主干道进口 = 信号里"同时放行进口数最多"的那个相位所服务的进口."""
    best_edges, best_n = set(), 0
    for stage in M['stages']:
        edges = {M['link_edge'][li][0] for li in stage if li in M['link_edge']}
        edges &= set(approaches)
        if len(edges) > best_n:
            best_n, best_edges = len(edges), edges
    if best_n >= 2:
        return best_edges
    # 退化: 取车道数最多的两个进口
    ranked = sorted(approaches,
                    key=lambda e: net.getEdge(e).getLaneNumber(), reverse=True)
    return set(ranked[:2])


# ---------------------------------------------------------------- redesign
def redesign(junction_dir):
    gr_path = os.path.join(junction_dir, 'generate_routes.py')
    src = read_source(gr_path)
    configs = parse_configs(src)
    net_rel = parse_net_rel(src)
    net = sumolib.net.readNet(os.path.join(junction_dir, net_rel),
                              withPrograms=True, withConnections=True)
    models = build_signal_model(net)
    if not models:
        print(f"[skip] {os.path.basename(junction_dir)}: 无信号配时")
        return
    M = models[list(models)[0]]
    approaches = list(next(iter(configs.values())).keys())
    main = detect_main_approaches(net, M, approaches)

    # 初始化 increasing 为主干道结构 (峰值 20 veh/min 作为名义值, 后面缩放).
    # 主/支路各自内部再给递减权重, 避免多个方向数值完全相同 (类似 France_Massy 的 A>=B).
    new = {}
    for pat, cfg in configs.items():
        if pat == 'increasing_demand':
            main_list = [e for e in cfg if e in main]
            side_list = [e for e in cfg if e not in main]
            arr = {}
            for i, e in enumerate(main_list):
                w = 1.0 - 0.12 * i
                arr[e] = [max(1, round(20 * w * s)) for s in INC_MAIN_SHAPE]
            for i, e in enumerate(side_list):
                w = 1.0 - 0.10 * i
                arr[e] = [max(1, round(20 * w * s)) for s in INC_SIDE_SHAPE]
            new[pat] = arr
        else:
            new[pat] = {e: [int(v) for v in arr] for e, arr in cfg.items()}

    route_dir = os.path.join(junction_dir, 'routes')
    name = os.path.basename(junction_dir)
    print(f"\n### {name}   主干道进口: {sorted(main)}")

    for it in range(MAX_ITER):
        write_block(gr_path, new)
        regenerate(gr_path)
        changed = False
        report = []
        for pat in TARGET_X:
            if pat not in new:
                continue
            rf = os.path.join(route_dir, f'{pat}.rou.xml')
            x = peak_X(net, M, rf)
            tgt = TARGET_X[pat]
            report.append((pat, x, tgt))
            if abs(x - tgt) > TOL and x > 0:
                f = tgt / x
                new[pat] = {e: [max(1, round(v * f)) for v in arr]
                            for e, arr in new[pat].items()}
                changed = True
        if not changed:
            break
    # 最终写回并生成一次
    write_block(gr_path, new)
    regenerate(gr_path)
    for pat in TARGET_X:
        if pat not in new:
            continue
        rf = os.path.join(route_dir, f'{pat}.rou.xml')
        x = peak_X(net, M, rf)
        flag = 'ok' if abs(x - TARGET_X[pat]) <= TOL + 0.03 else '≈'
        print(f"    {pat:<24} peakX={x:.2f} (target {TARGET_X[pat]}) {flag}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--junction', help='单个路口目录')
    ap.add_argument('--all', action='store_true', help='处理除 France_Massy 外全部')
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if args.all:
        dirs = sorted(glob.glob(os.path.join(root, 'junction_scenarios', '*')))
        dirs = [d for d in dirs if os.path.isdir(d)
                and os.path.exists(os.path.join(d, 'generate_routes.py'))
                and os.path.basename(d) != 'France_Massy']
    elif args.junction:
        dirs = [os.path.abspath(args.junction)]
    else:
        ap.error('给 --junction <dir> 或 --all')
    for d in dirs:
        redesign(d)


if __name__ == '__main__':
    main()
