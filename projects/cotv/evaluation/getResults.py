import argparse
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

if 'SUMO_HOME' in os.environ:
    tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
    sys.path.append(tools)
else:
    sys.exit("please declare environment variable 'SUMO_HOME'")

import sumolib


# def choose_files(path, scenario, avg_num, recover_bool, safety):
#     """
#     Choose the corresponding output files for multiple simulation episodes, tripinfo files included as default
#
#     Parameters
#     ----------
#     path: str, path to scenario directory
#     scenario: str, scenario name
#     avg_num: int, how many episodes to get the average, default is 8
#     recover_bool: bool, whether to calibrate output file format
#
#     Returns
#     -------
#     file_dict: dict, {file_type: [file_name*avg_num]}
#     """
#     file_num = 0
#     if safety:
#         related_file_list = ['-ssm.xml']  # except for tripinfo file, such as ['-emission.xml', '-queue.xml', '_emission.csv']
#         file_dict = {'-tripinfo.xml': [], '-ssm.xml': []}
#     else:
#         related_file_list = []
#         file_dict = {'-tripinfo.xml': []}
#     scenarios_list = os.listdir(path)
#     if scenario in scenarios_list:
#         dir_path = os.path.join(path, scenario)
#         for file in os.listdir(dir_path):
#             if file.endswith('tripinfo.xml'):
#                 if recover_bool:
#                     recover_xml(dir_path + '/' + file)
#                 file_dict['-tripinfo.xml'].append(file)
#                 file_num += 1
#
#                 file_suffix = file.split('-tripinfo')[0]
#                 for each in related_file_list:
#                     file_name = file_suffix + each
#                     if recover_bool:
#                         recover_xml(dir_path + '/' + file)
#                     file_dict[each].append(file_name)
#             if file_num == avg_num:
#                 break
#     print('Evaluated files:', file_dict['-tripinfo.xml'])
#     return file_dict

def choose_files(path, scenario, avg_num, recover_bool, safety):
    """
    Choose the LAST 'avg_num' output files (sorted by time) to evaluate converged performance.
    """
    file_num = 0
    if safety:
        related_file_list = ['-ssm.xml']
        file_dict = {'-tripinfo.xml': [], '-ssm.xml': []}
    else:
        related_file_list = []
        file_dict = {'-tripinfo.xml': []}

    scenarios_list = os.listdir(path)
    if scenario in scenarios_list:
        dir_path = os.path.join(path, scenario)

        # --- [修改开始] ---
        # 1. 获取该目录下所有 tripinfo.xml 文件
        all_files = [f for f in os.listdir(dir_path) if f.endswith('tripinfo.xml')]

        # 2. 按修改时间排序 (从旧到新)，确保我们取到的是最后训练出来的
        all_files.sort(key=lambda x: os.path.getmtime(os.path.join(dir_path, x)))

        # 3. 取最后 avg_num 个文件 (如果文件不够，就取全部)
        # 例如 avg_num=50，这里就取列表最后50个
        target_files = all_files[-avg_num:]

        print(f"Scenario [{scenario}]: Found {len(all_files)} files. Evaluating the LAST {len(target_files)} files.")

        # 4. 遍历筛选出的文件进行处理
        for file in target_files:
            if recover_bool:
                recover_xml(dir_path + '/' + file)

            file_dict['-tripinfo.xml'].append(file)

            file_suffix = file.split('-tripinfo')[0]
            for each in related_file_list:
                file_name = file_suffix + each
                # 检查附属文件是否存在
                if os.path.exists(os.path.join(dir_path, file_name)):
                    if recover_bool:
                        recover_xml(dir_path + '/' + file_name)
                    file_dict[each].append(file_name)
        # --- [修改结束] ---

    print('Evaluated files:', file_dict['-tripinfo.xml'])
    return file_dict

def recover_xml(file_path):
    """ Recovers incomplete output xml files written during the simulation,
    closing tag element is probably missing when simulation terminates """
    cmd = "xmllint --valid " + file_path + " --recover --output " + file_path
    print()
    print('-----')
    print('Recover the xml file')
    os.system(cmd)


def get_main_metric(tripinfo_files, path, speed_limit):
    print()
    print('---------')
    print(path.split('/')[-1])
    fuel = [0] * len(tripinfo_files)
    CO2 = [0] * len(tripinfo_files)
    duration = [0] * len(tripinfo_files)
    all_trip_length = []
    finished_trip_num = []
    tt_veh = {}  # {veh_id: [travel_time_i]}
    for i in range(0, len(tripinfo_files)):
        trip_length = {}  # {trip length(m): vehicle count}
        for trip in sumolib.output.parse(path + '/' + tripinfo_files[i], ['tripinfo']):
            duration[i] += float(trip.duration)  # sum of travel time
            # travel time for individual vehicles
            if trip.id not in tt_veh.keys():
                tt_veh.update({trip.id: [float(trip.duration)]})
            else:
                tt_veh[trip.id].append(float(trip.duration))

            fuel[i] += float(trip['emissions'][0].fuel_abs)
            CO2[i] += float(trip['emissions'][0].CO2_abs)

            triplength = float(trip.routeLength)
            if trip_length.get(triplength):
                trip_length[triplength] += 1
            else:
                trip_length.update({triplength: 1})
        all_trip_length.append(sum(triplength * num for triplength, num in trip_length.items()))
        finished_trip_num.append(sum(num for num in trip_length.values()))  # only finished trip in tripinfo file

    # get average value and convert unit
    avg_all_trip_length = np.mean(all_trip_length)
    avg_finished_trip_num = np.mean(finished_trip_num)
    print('Average finished trip number in this scenario: ', avg_finished_trip_num)
    print('Average vehicle trip length (m): ', avg_all_trip_length / avg_finished_trip_num)
    fuell = np.mean(fuel) / (avg_all_trip_length / 100)  # ml/m -> l/100km
    print(f'fuel: avg-{fuell}, med-{np.median(fuel) / (avg_all_trip_length / 100)}, std-{np.std(fuel / (avg_all_trip_length / 100))}')
    CO22 = np.mean(CO2) / avg_all_trip_length  # mg/m -> g/km
    print(f'CO2: avg-{CO22}, med-{np.median(CO2) / avg_all_trip_length}, std-{np.std(CO2 / avg_all_trip_length)}')
    delayy = (np.mean(duration) - avg_all_trip_length / speed_limit) / avg_finished_trip_num
    print(f'delay: avg-{delayy}, med-{(np.median(duration)  - avg_all_trip_length / speed_limit) / avg_finished_trip_num}, std-{np.std(duration / avg_finished_trip_num - avg_all_trip_length / speed_limit)}')
    durationn = np.mean(duration) / avg_finished_trip_num
    print(f'duration: avg-{durationn}, med-{np.median(duration) / avg_finished_trip_num}, std-{np.std(duration / avg_finished_trip_num)}')

    return fuell, CO22, durationn, delayy, tt_veh


def get_safety_metric(ssm_files, path):
    TTC = [0] * len(ssm_files)
    for i in range(0, len(ssm_files)):
        TTC_count = 0
        for conflict in sumolib.output.parse(path + '/' + ssm_files[i], ['conflict']):
            try:
                TTCSpan = (conflict['TTCSpan'][0].values).split(' ')
                for each in TTCSpan:
                    if each == 'NA':
                        pass
                    elif float(each) <= 3.00:
                        TTC_count += 1
            except:
                pass
        TTC[i] = TTC_count
    print("TTC:", TTC)
    print('Average TTC number < 3.0 sec: %f' % (np.mean(TTC)))
    return np.mean(TTC)

def have_df_metric(scen_file_dict, path_dir, speed_limit, scenarios_legend, safety):
    avg_fuel = []
    avg_CO2 = []
    avg_dura = []
    avg_delay = []
    avg_ttc = []

    travelt_all = []
    traveltime_df = pd.DataFrame()
    scen_tag = []
    for scenario in scen_file_dict.keys():
        fuel, CO2, duration, delay, travelt = get_main_metric(scen_file_dict[scenario]['-tripinfo.xml'],
                                                              path_dir + '/' + scenario, speed_limit)
        avg_fuel.append(fuel)
        avg_CO2.append(CO2)
        avg_dura.append(duration)
        avg_delay.append(delay)

        traveltime_avg_each_vehicle = []
        for tt_list in travelt.values():
            traveltime_avg_each_vehicle.append(np.mean(tt_list))
        travelt_all.extend(traveltime_avg_each_vehicle)
        if scenarios_legend:
            scen_tag += [scenarios_legend[list(scen_file_dict.keys()).index(scenario)]] \
                * len(traveltime_avg_each_vehicle)
            traveltime_df.insert(len(traveltime_df.columns),
                                 scenarios_legend[list(scen_file_dict.keys()).index(scenario)],
                                 traveltime_avg_each_vehicle)
        else:
            scen_tag += [scenario] * len(traveltime_avg_each_vehicle)
            traveltime_df.insert(len(traveltime_df.columns), scenario, traveltime_avg_each_vehicle)

        if safety:
            ttc = get_safety_metric(scen_file_dict[scenario]['-ssm.xml'], path_dir + '/' + scenario)
            avg_ttc.append(ttc)


    dataframe = pd.DataFrame(
        {'Scenario': scen_file_dict.keys(), 'Fuel consumption l/100km': avg_fuel, 'CO2 emission g/1km': avg_CO2,
         'Average travel time': avg_dura, 'Delay': avg_delay})
    if safety:
        dataframe.insert(dataframe.shape[1], 'TTC', avg_ttc)

    print()
    print("Main traffic statistics:")
    print(dataframe)
    print("Statistics of travel time (sec)")
    print(traveltime_df.describe())
    return travelt_all, scen_tag


def traveltime_hist(df, scenarios_legend):
    fig, ax = plt.subplots()
    sns.histplot(data=df, x='Travel time (sec)', hue='Scenario', ax=ax, kde=True)
    plt.xticks(fontsize=13)
    plt.yticks(fontsize=13)
    ax.set_xlabel("Travel time (sec)", fontsize=13)
    ax.set_ylabel("# Vehicles", fontsize=13)
    plt.grid()
    plt.show()


def parse_args(args):
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Parse argument used when evaluating an experiment result.",
        epilog="python outputFilesProcessing.py")

    # necessary
    parser.add_argument(
        '--scen', nargs='+',
        help='The list of several scenario names.')

    # optional
    parser.add_argument(
        '--output_dir', type=str, default="../output/",
        help='The directory of output files contains multiple scenarios.')

    parser.add_argument(
        '--scen_legend', nargs='+',
        help='The list of several scenario names in figure legend.')

    parser.add_argument(
        '--speed_limit', type=int, default=15,
        help='Speed limit.')

    parser.add_argument(
        '--avg_num', type=int, default=8,
        help='How many scenarios to get the average result.')

    parser.add_argument(
        '--recover', type=bool, default=False,
        help='About xml.etree.ElementTree.ParseError, set to True')

    parser.add_argument(
        '--no_safety', action='store_false',
        help='Whether to include traffic safety statistics (i.e., TTC)')


    return parser.parse_known_args(args)[0]


def main(args):
    flags = parse_args(args)
    if not flags.scen:
        raise ValueError("Unable to find necessary options: --scen.")

    path_dir = flags.output_dir
    scenarios_list = flags.scen
    scenarios_legend = flags.scen_legend
    speed_limit = flags.speed_limit
    avg_num = flags.avg_num
    recover_bool = flags.recover
    safety = flags.no_safety

    scen_file_dict = {}
    for scenario in scenarios_list:
        scen_file_dict.update({scenario: choose_files(path_dir, scenario, avg_num, recover_bool, safety)})

    # === 基础交通指标 ===
    have_df_metric(scen_file_dict, path_dir, speed_limit, scenarios_legend, safety)

    # === iTransformer 在线预测性能评估 ===
    scen_name = scenarios_list[0]
    scen_dir = os.path.join(path_dir, scen_name)
    loss_dir = os.path.join(scen_dir, "loss_data")

    import datetime

    print("\n=== iTransformer Online Prediction (Streaming Log) ===")

    # -------------------------------------------------------
    # 1. 读取整体指标：loss.log（step, loss, MAE, y_true_mean, y_pred_mean）
    # -------------------------------------------------------
    log_file = os.path.join(loss_dir, "loss.log")

    if not os.path.exists(log_file):
        print(f"[ITS][Eval] No online prediction metrics (loss.log) found under {loss_dir}")
        return

    arr = np.loadtxt(log_file, delimiter=",", skiprows=1)
    if arr.ndim == 1:
        arr = np.expand_dims(arr, 0)
    if arr.shape[1] != 5:
        raise ValueError(
            f"[ITS][ERROR] Unexpected loss.log format {arr.shape}, "
            f"expected 5 columns: step, loss, MAE, y_true, y_pred"
        )

    steps, losses, mae_arr, y_true, y_pred = arr.T

    # === 计算整体误差指标 ===
    rmse = np.sqrt(np.mean((y_pred - y_true) ** 2))
    mae = np.mean(np.abs(y_pred - y_true))
    mask = np.abs(y_true) > 1e-3
    mape = np.mean(
        np.abs((y_pred[mask] - y_true[mask]) / (y_true[mask] + 1e-8))
    ) * 100 if np.any(mask) else 0.0

    print(">>> Overall (all variables pooled together)")
    print(f"Samples:           {len(losses)}")
    print(f"L1 loss (mean):    {np.mean(losses):.6f} ± {np.std(losses):.6f}")
    print(f"MAE(mean from log):{np.mean(mae_arr):.6f} ± {np.std(mae_arr):.6f}")
    print(f"MAE(recalc):       {mae:.6f}")
    print(f"RMSE:              {rmse:.6f}")
    print(f"MAPE:              {mape:.2f}%")
    print(f"y_true_mean={np.mean(y_true):.4f}, y_pred_mean={np.mean(y_pred):.4f}")

    # -------------------------------------------------------
    # 2. 读取四个变量的指标：loss_detail.log
    #    列顺序:
    #    step,
    #    dens_true_mean,dens_pred_mean,dens_mae,
    #    speed_true_mean,speed_pred_mean,speed_mae,
    #    queue_true_mean,queue_pred_mean,queue_mae,
    #    dist_true_mean,dist_pred_mean,dist_mae
    # -------------------------------------------------------
    detail_file = os.path.join(loss_dir, "loss_detail.log")

    if not os.path.exists(detail_file):
        print(f"\n[ITS][Eval] No loss_detail.log found under {loss_dir} (skip per-variable metrics)")
        detail_arr = None
    else:
        detail_arr = np.loadtxt(detail_file, delimiter=",", skiprows=1)
        if detail_arr.ndim == 1:
            detail_arr = np.expand_dims(detail_arr, 0)
        if detail_arr.shape[1] != 13:
            raise ValueError(
                f"[ITS][ERROR] Unexpected loss_detail.log format {detail_arr.shape}, "
                f"expected 13 columns."
            )

        (
            step_d,
            dens_true_mean, dens_pred_mean, dens_mae,
            speed_true_mean, speed_pred_mean, speed_mae,
            queue_true_mean, queue_pred_mean, queue_mae,
            dist_true_mean, dist_pred_mean, dist_mae
        ) = detail_arr.T

        def stat_per_var(name, t_mean, p_mean, mae_vec):
            bias = np.mean(p_mean - t_mean)
            rmse_mean = np.sqrt(np.mean((p_mean - t_mean) ** 2))
            mae_mean = np.mean(mae_vec)
            mae_std = np.std(mae_vec)
            return {
                "name": name,
                "true_mean": float(np.mean(t_mean)),
                "pred_mean": float(np.mean(p_mean)),
                "bias": float(bias),
                "rmse_mean": float(rmse_mean),
                "mae_mean": float(mae_mean),
                "mae_std": float(mae_std),
            }

        dens_stat = stat_per_var("density", dens_true_mean, dens_pred_mean, dens_mae)
        speed_stat = stat_per_var("speed", speed_true_mean, speed_pred_mean, speed_mae)
        queue_stat = stat_per_var("queue", queue_true_mean, queue_pred_mean, queue_mae)
        dist_stat = stat_per_var("dist", dist_true_mean, dist_pred_mean, dist_mae)

        print("\n>>> Per-variable metrics (mean over training steps)")
        for s in [dens_stat, speed_stat, queue_stat, dist_stat]:
            print(
                f"{s['name']}: "
                f"MAE={s['mae_mean']:.6f}±{s['mae_std']:.6f}, "
                f"RMSE_mean={s['rmse_mean']:.6f}, "
                f"true_mean={s['true_mean']:.4f}, pred_mean={s['pred_mean']:.4f}, "
                f"bias={s['bias']:.6f}"
            )

    # -------------------------------------------------------
    # 3. 保存结果到 CSV（整体 + 四个变量）
    # -------------------------------------------------------
    timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    os.makedirs(loss_dir, exist_ok=True)

    # 3.1 整体指标
    overall_csv_path = os.path.join(loss_dir, f"loss_metrics_{timestamp}.csv")
    df_overall = pd.DataFrame({
        "Timestamp": [timestamp],
        "Samples": [len(losses)],
        "L1_loss(mean)": [np.mean(losses)],
        "L1_loss(std)": [np.std(losses)],
        "MAE(mean)": [np.mean(mae_arr)],
        "MAE(std)": [np.std(mae_arr)],
        "RMSE": [rmse],
        "MAPE(%)": [mape],
        "y_true_mean": [np.mean(y_true)],
        "y_pred_mean": [np.mean(y_pred)],
    })
    df_overall.to_csv(overall_csv_path, index=False)
    print(f"[ITS][Eval] Overall metrics saved -> {overall_csv_path}")

    # 3.2 四个变量指标
    if detail_arr is not None:
        per_var_csv_path = os.path.join(loss_dir, f"loss_detail_metrics_{timestamp}.csv")
        df_per_var = pd.DataFrame(
            [dens_stat, speed_stat, queue_stat, dist_stat]
        )
        df_per_var.to_csv(per_var_csv_path, index=False)
        print(f"[ITS][Eval] Per-variable metrics saved -> {per_var_csv_path}")


if __name__ == '__main__':
    main(sys.argv[1:])

