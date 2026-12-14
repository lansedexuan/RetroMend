'''
Author: WANG Maonan
Description: 单路口"信号控制下最大流量"分析 (Signalized-intersection capacity analysis)

目的: 给 12 个路口设计车流时, 先算出【整个路口在信号灯控制下能通过的最大流量】,
      再据此生成不会"所有方向都堵死"的 route.

关键点 (与逐个进口道单独算容量不同):
  * 路口是【时分复用】的: 各保护相位互斥, 绿灯要分给不同方向, 所以真正的上限是
    "关键车流比之和" Y = Σ_stage max_movement( q/s ) 必须 <= Y_max.
    - q: 该转向的需求 (veh/h);  s: 该转向的饱和流率 = 车道数 * SAT_FLOW
    - stage: 一组【可以同时放行】的转向 (由信号相位结构决定, 只用结构不用具体绿灯时长)
    - Y_max: 实际可达的关键车流比上限 (考虑损失时间, 经验值 ~0.85-0.90)
  * 因此即使每个进口单独看 v/c<1, 只要 Y>1 路口整体就会过饱和、所有方向排队.
  * 该方法【不依赖当前(可能非最优)的配时】, 给出的是最优配时下的能力上限, 便于生成流量.

另外还检查【排队溢出/spillback】: 进口路段很短时, 一个周期红灯积累的排队若超过路段
存储长度, 也会堵死 (与 v/c 无关).

用法:
    conda run -n tshub python scripts/analyze_flow_capacity.py \
        --net junction_scenarios/France_Massy/networks/normal.net.xml \
        --route-dir junction_scenarios/France_Massy/routes --interval 2 2 2 2 2

    # 只想知道"这个路口最多能放多少车" + 给定方向占比的建议 veh/min:
    conda run -n tshub python scripts/analyze_flow_capacity.py \
        --net .../normal.net.xml --route .../high_density.rou.xml --interval 2 2 2 2 2
'''
import os
import argparse
from collections import defaultdict
from xml.etree import ElementTree as ET

import sumolib

# --- 工程经验常数 (可调) ---
SAT_FLOW = 1800.0   # 饱和流率 veh/h/lane
VEH_LEN = 5.0       # 车长 (与 generate_routes.py veh_type 一致)
MIN_GAP = 2.5       # SUMO 默认最小间距
SLOT = VEH_LEN + MIN_GAP
Y_MAX = 0.90        # 关键车流比上限 (最优配时下路口可达饱和度); 设计建议再留余量到 ~0.8


# ----------------------------------------------------------------------------
# 1. 信号结构: 从相位里提取"可同时放行的转向组(stage)", 不使用具体绿灯时长
# ----------------------------------------------------------------------------
def build_signal_model(net):
    """返回 tls_id -> {
        'stages': [set(linkIndex,...), ...]   # 每个 stage 一组同时为 G 的 link
        'lost_time': float                    # 黄灯/全红损失时间(秒)
        'cycle_raw': float                    # 原始配时周期(仅供参考)
        'link_edge': {linkIndex: (inEdgeID, outEdgeID)}
        'link_perm': {linkIndex: bool}        # 是否只有渗透绿(permissive right/left)
    }
    """
    models = {}
    for tls in net.getTrafficLights():
        programs = tls.getPrograms()
        if not programs:
            continue
        prog = list(programs.values())[0]
        phases = prog.getPhases()
        cycle_raw = sum(p.duration for p in phases)
        n_links = len(phases[0].state)

        # 每个 link 出现过 G / g 的情况
        has_G = [False] * n_links
        has_g = [False] * n_links
        stages = []
        lost = 0.0
        for p in phases:
            gset = frozenset(i for i, ch in enumerate(p.state) if ch == 'G')
            for i, ch in enumerate(p.state):
                if ch == 'G':
                    has_G[i] = True
                elif ch == 'g':
                    has_g[i] = True
            if gset:
                if gset not in stages:
                    stages.append(gset)
            if 'y' in p.state:      # 含黄灯的相位计入损失时间
                lost += p.duration

        # link -> (inEdge, outEdge)
        link_edge = {}
        for inLane, outLane, linkIndex in tls.getConnections():
            link_edge[linkIndex] = (inLane.getEdge().getID(),
                                    outLane.getEdge().getID())
        link_perm = {i: (has_g[i] and not has_G[i]) for i in range(n_links)}

        models[tls.getID()] = {
            'stages': [set(s) for s in stages],
            'lost_time': lost,
            'cycle_raw': cycle_raw,
            'link_edge': link_edge,
            'link_perm': link_perm,
        }
    return models


# ----------------------------------------------------------------------------
# 2. 需求统计: 直接从 route 文件按【转向 (inEdge->outEdge)】统计, 得到真实转向比
# ----------------------------------------------------------------------------
def count_movements(route_file, interval_min):
    """返回:
        mv_counts[(inEdge,outEdge)] -> [每个时间片车辆数]
        edge_counts[inEdge] -> [每个时间片车辆数]
    """
    bounds, t = [], 0.0
    for m in interval_min:
        bounds.append((t, t + m * 60.0)); t += m * 60.0

    mv_counts = defaultdict(lambda: [0] * len(interval_min))
    edge_counts = defaultdict(lambda: [0] * len(interval_min))
    for veh in ET.parse(route_file).getroot().iter('vehicle'):
        r = veh.find('route')
        if r is None or not r.get('edges'):
            continue
        edges = r.get('edges').split()
        in_e = edges[0]
        out_e = edges[1] if len(edges) > 1 else edges[0]
        depart = float(veh.get('depart', 0.0))
        for k, (lo, hi) in enumerate(bounds):
            if lo <= depart < hi:
                mv_counts[(in_e, out_e)][k] += 1
                edge_counts[in_e][k] += 1
                break
    return mv_counts, edge_counts, bounds


def movement_saturation(net, in_e, out_e):
    """该转向的饱和流率 = 服务它的车道数 * SAT_FLOW."""
    edge = net.getEdge(in_e)
    nlane = 0
    for lane in edge.getLanes():
        for conn in lane.getOutgoing():
            if conn.getTo().getID() == out_e:
                nlane += 1
                break
    nlane = max(nlane, 1)
    return nlane * SAT_FLOW


def compute_Y_series(net, M, mv_counts, interval_min):
    """给定信号模型 M 与逐时间片转向车辆数, 返回每个时间片的关键车流比 Y.
    X = Y / Y_MAX 即路口饱和度. 供 redesign_flows.py 复用.
    """
    mv_link = {ab: li for li, ab in M['link_edge'].items()}
    sat = {ab: movement_saturation(net, *ab) for ab in mv_counts}
    Ys = []
    for k in range(len(interval_min)):
        minutes = interval_min[k]
        dem_h = {ab: (arr[k] / (minutes / 60.0) if minutes else 0.0)
                 for ab, arr in mv_counts.items()}
        Y = 0.0
        for stage in M['stages']:
            best = 0.0
            for ab, li in mv_link.items():
                if li in stage and sat.get(ab):
                    best = max(best, dem_h[ab] / sat[ab])
            Y += best
        Ys.append(Y)
    return Ys


# ----------------------------------------------------------------------------
# 3. 主分析
# ----------------------------------------------------------------------------
def analyze(net_file, route_file, interval_min):
    net = sumolib.net.readNet(net_file, withPrograms=True, withConnections=True)
    models = build_signal_model(net)
    if not models:
        print("!! 该路网未读到信号配时, 无法做信号容量分析"); return
    tls_id = list(models)[0]
    M = models[tls_id]

    mv_counts, edge_counts, _ = count_movements(route_file, interval_min)
    entry_edges = sorted(edge_counts)

    print("=" * 82)
    print(f"ROUTE: {os.path.basename(route_file)}   NET: {os.path.basename(net_file)}   TLS: {tls_id}")
    print("=" * 82)

    # --- 进口道几何 + 存储容量 ---
    print(f"{'approach edge':<26}{'lanes':>6}{'len(m)':>9}{'storage(veh)':>14}")
    print("-" * 82)
    storage = {}
    for eid in entry_edges:
        e = net.getEdge(eid)
        st = e.getLaneNumber() * e.getLength() / SLOT
        storage[eid] = st
        print(f"{eid:<26}{e.getLaneNumber():>6}{e.getLength():>9.1f}{st:>14.1f}")
    print()

    # --- 信号 stage 结构 (只用结构, 不用配时) ---
    print(f"Signal stages (可同时放行的转向组; 损失时间 L={M['lost_time']:.0f}s, 原始周期={M['cycle_raw']:.0f}s):")
    for si, stage in enumerate(M['stages']):
        movs = []
        for li in sorted(stage):
            if li in M['link_edge']:
                a, b = M['link_edge'][li]
                movs.append(f"{a}->{b}")
        print(f"  stage {si}: {'  |  '.join(movs)}")
    perms = [M['link_edge'][li] for li, p in M['link_perm'].items() if p and li in M['link_edge']]
    if perms:
        print("  permissive(渗透放行, 不占关键相位): "
              + ", ".join(f"{a}->{b}" for a, b in perms))
    print()

    # --- 逐时间片: 关键车流比 Y 与路口饱和度 X = Y/Y_max ---
    # link 索引: (inEdge,outEdge) -> linkIndex
    mv_link = {ab: li for li, ab in M['link_edge'].items()}
    # 预存每个转向的饱和流率
    sat = {ab: movement_saturation(net, *ab) for ab in mv_counts}

    print(f"{'interval':<12}{'Y(关键车流比)':>16}{'X=Y/Ymax':>12}{'  状态':>8}")
    print("-" * 82)
    stage_share = None  # 用于估算最大流量: k = Σ_stage max(p/s)
    Y_list = []
    per_interval_stage_y = []
    for k in range(len(interval_min)):
        minutes = interval_min[k]
        # 每个转向的需求 veh/h
        dem_h = {}
        for ab, arr in mv_counts.items():
            dem_h[ab] = arr[k] / (minutes / 60.0) if minutes else 0.0
        # 每个 stage 的关键车流比
        Y = 0.0
        stage_ys = []
        for stage in M['stages']:
            ymax_stage = 0.0
            crit = None
            for ab, li in mv_link.items():
                if li in stage and sat.get(ab):
                    y = dem_h.get(ab, 0.0) / sat[ab]
                    if y > ymax_stage:
                        ymax_stage, crit = y, ab
            Y += ymax_stage
            stage_ys.append((crit, ymax_stage))
        Y_list.append(Y)
        per_interval_stage_y.append(stage_ys)
        X = Y / Y_MAX
        state = "XX 过饱和" if X > 1.0 else ("!  接近上限" if X > 0.85 else "ok")
        print(f"int{k:<9}{Y:>16.3f}{X:>12.2f}{state:>12}")
    print("-" * 82)

    # --- 排队溢出 (spillback) 检查: 用 Webster 最优周期估红灯, 看排队是否超过存储 ---
    Ypeak = max(Y_list)
    kpeak = Y_list.index(Ypeak)
    L = M['lost_time']
    if Ypeak < 0.95:
        C0 = min(180.0, max(40.0, (1.5 * L + 5) / (1 - Ypeak)))  # Webster 最优周期
    else:
        C0 = 180.0
    print(f"\n最忙时段 int{kpeak}:  Y={Ypeak:.3f}  =>  最优周期约 C0={C0:.0f}s")
    print("排队溢出检查 (该时段关键转向, 红灯积累排队 vs 进口存储):")
    minutes = interval_min[kpeak]
    for stage_i, (crit, ystage) in enumerate(per_interval_stage_y[kpeak]):
        if crit is None:
            continue
        in_e, out_e = crit
        dem_h = mv_counts[crit][kpeak] / (minutes / 60.0) if minutes else 0.0
        g_i = (C0 - L) * (ystage / Ypeak) if Ypeak else 0.0   # 最优绿灯
        red = C0 - g_i
        q_red = dem_h / 3600.0 * red      # 一个周期红灯到达(=最大排队)
        st = storage.get(in_e, 1e9)
        flag = "  <== 溢出! 排队超过路段存储" if q_red > st else ""
        print(f"  {in_e}->{out_e}: 需求{dem_h:>5.0f}veh/h  绿{g_i:>4.0f}s 红{red:>4.0f}s  "
              f"排队~{q_red:>4.1f}veh / 存储{st:>4.1f}veh{flag}")

    # --- 路口最大流量 (给定当前方向占比) ---
    # Y 随总流量线性缩放: Y = Q_total * k. 求 k 用【全时段合计】的方向占比.
    tot_mv = {ab: sum(arr) for ab, arr in mv_counts.items()}
    tot_all = sum(tot_mv.values()) or 1.0
    # 每分钟总量 (全时段)
    total_minutes = sum(interval_min)
    # k = Σ_stage max_movement( share/s ), share = 单位总流量下该转向的比例
    k = 0.0
    for stage in M['stages']:
        best = 0.0
        for ab, li in mv_link.items():
            if li in stage and sat.get(ab):
                share = tot_mv.get(ab, 0.0) / tot_all
                best = max(best, share / sat[ab])
        k += best
    if k > 0:
        Q_max_h = Y_MAX / k                    # 最大总流量 veh/h
        Q_max_vm = Q_max_h / 60.0
        cur_vm = tot_all / total_minutes        # 当前平均总流量 veh/min
        print(f"\n【信号控制下路口最大总流量】(按当前方向占比, Y_max={Y_MAX}):")
        print(f"  ~ {Q_max_h:.0f} veh/h  = {Q_max_vm:.1f} veh/min  "
              f"(当前平均 {cur_vm:.1f} veh/min, 利用率 {cur_vm/Q_max_vm:.0%})")
        print("  按当前方向占比, 各进口建议【峰值】上限 veh/min (再留 ~10% 余量 => *0.9):")
        for eid in entry_edges:
            share = sum(tot_mv[ab] for ab in tot_mv if ab[0] == eid) / tot_all
            emax_vm = Q_max_vm * share * 0.9
            print(f"    {eid:<26} <= {emax_vm:>4.1f} veh/min")
    print()


def main():
    ap = argparse.ArgumentParser(description="Signalized single-intersection capacity analysis")
    ap.add_argument("--net", required=True)
    ap.add_argument("--route")
    ap.add_argument("--route-dir")
    ap.add_argument("--interval", nargs="+", type=float, required=True,
                    help="每个时间片时长(分钟), 与 generate_routes 的 interval 一致")
    args = ap.parse_args()

    routes = []
    if args.route:
        routes.append(args.route)
    if args.route_dir:
        routes += sorted(os.path.join(args.route_dir, f)
                         for f in os.listdir(args.route_dir) if f.endswith(".rou.xml"))
    if not routes:
        ap.error("give --route or --route-dir")
    for rf in routes:
        analyze(args.net, rf, args.interval)


if __name__ == "__main__":
    main()
