'''
Author: WANG Maonan
Date: 2025-07-17 13:01:58
LastEditors: Please set LastEditors
Description: 车辆 Route 生成
LastEditTime: 2026-02-27 12:50:36
'''
from tshub.utils.init_log import set_logger
from tshub.utils.get_abs_path import get_abs_path
from tshub.sumo_tools.generate_routes import generate_route

# 初始化日志
current_file_path = get_abs_path(__file__)
set_logger(current_file_path('./'), file_log_level='WARNING', terminal_log_level='INFO')

# 开启仿真 --> 指定 net 文件
sumo_net = current_file_path("./networks/normal.net.xml")

traffic_flow_configs = {
    # 1. 稳定低密度 (X~0.35)
    "low_density": {
        '157863208#0.1590': [6, 4, 6, 5, 6],
        '252712271#0.589': [3, 4, 3, 4, 5],
        '-1106233488.150': [4, 5, 6, 4, 6],
    },

    # 2. 波动通勤 (时段错峰, X~0.55)
    "fluctuating_commuter": {
        '157863208#0.1590': [12, 10, 9, 6, 4],
        '252712271#0.589': [5, 6, 9, 11, 12],
        '-1106233488.150': [5, 7, 11, 7, 5],
    },

    # 3. 饱和高密度 (最难但可解, X~0.72)
    "high_density": {
        '157863208#0.1590': [13, 11, 13, 13, 12],
        '252712271#0.589': [10, 11, 9, 11, 12],
        '-1106233488.150': [11, 12, 13, 11, 13],
    },

    # 4. 随机扰动 (随机尖峰, X~0.68)
    "random_perturbation": {
        '157863208#0.1590': [18, 9, 8, 8, 8],
        '252712271#0.589': [8, 8, 18, 8, 8],
        '-1106233488.150': [7, 7, 7, 7, 15],
    },

    # 5. 递增需求 (主干道主导+递增, 支路≈主向40%)
    "increasing_demand": {
        '157863208#0.1590': [7, 11, 12, 16, 17],
        '252712271#0.589': [6, 10, 11, 13, 16],
        '-1106233488.150': [4, 5, 5, 6, 6],
    },

}

for config_id, config_info in traffic_flow_configs.items():
    generate_route(
        sumo_net=sumo_net,
        interval=[2,2,2,2,2], # 共有 10 min
        edge_flow_per_minute=config_info,
        edge_turndef={},
        veh_type={
            'background': {'color':'220,220,220', 'length': 5, 'probability':1},
        },
        output_trip=current_file_path('./testflow.trip.xml'),
        output_turndef=current_file_path('./testflow.turndefs.xml'),
        output_route=current_file_path(f'./routes/{config_id}.rou.xml'),
        interpolate_flow=False,
        interpolate_turndef=False,
    )
