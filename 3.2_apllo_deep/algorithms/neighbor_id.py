# algorithms/neighbor_id.py
import numpy as np

def neighbor_identifying(pursuer_idx, circles, n_points=360):
    """
    算法1：判断第i个pursuer是否是evader的邻居
    circles: 所有阿波罗尼斯圆的列表
    """
    n = len(circles)
    if n == 1:
        return True

    # 1. 获取第i个圆的边界点集
    boundary = circles[pursuer_idx].get_boundary_points(n_points)

    # 2. 初始化L为所有边界点
    L = boundary.copy()
    other_indices = [j for j in range(n) if j != pursuer_idx]

    # 3. 依次检查每个其他圆
    for j in other_indices:
        circle_j = circles[j]
        # 过滤出被圆j包含的点
        mask = np.array([circle_j.contains(pt) for pt in L])
        if not np.any(mask):
            return False   # 某圆完全不包含任何点，则i不是邻居
        L = L[mask]

    # 所有其他圆都至少包含部分边界点
    return True