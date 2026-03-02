# utils/config.py - 根据错误分析文档修复
class Config:
    # 运动参数
    VP = 6.0                # pursuer速度
    VE = 3.0                # evader速度
    ALPHA = VE / VP         # 速度比 = 0.5
    DT = 1.0                # 仿真步长

    # ⭐ 环境参数（根据文档修复）
    MAX_STEPS = 60          # 从100改为60（文档建议）
    CAPTURE_RADIUS = 1.5    # 捕获半径（文档建议1.0-2.0）
    AREA_THRESHOLD = 0.3    # 主导区域面积阈值
    MAP_SIZE = 30.0         # 地图大小
    MIN_INIT_DIST = 15.0    # 最小初始距离（文档要求>15）

    # ⭐ QMIX参数（根据文档优化）
    BUFFER_SIZE = 50000     # 从10000增加到50000（文档建议）
    BATCH_SIZE = 32         # 保持32
    GAMMA = 0.99
    LR = 5e-4               # 文档建议5e-4
    
    # ⭐ 梯度裁剪（文档新增）
    GRAD_CLIP = 10.0
    
    # ⭐ 目标网络更新（文档建议软更新）
    TARGET_UPDATE_INTERVAL = 200
    TARGET_UPDATE_TAU = 0.005  # 软更新系数
    
    # ⭐ Epsilon参数（根据文档调整）
    EPSILON_START = 1.0
    EPSILON_END = 0.05      # 保持一定探索
    EPSILON_DECAY = 10000   # 较慢衰减

    # 训练参数
    N_EPISODES = 30000      # 充分训练
    EVAL_INTERVAL = 100
    SEED = 42
