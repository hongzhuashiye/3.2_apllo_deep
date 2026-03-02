# algorithms/area_calc.py
import numpy as np
from .apollonius import compute_all_circles

try:
    from shapely.geometry import Point
    from shapely.ops import unary_union
    SHAPELY_AVAILABLE = True
except ImportError:
    SHAPELY_AVAILABLE = False
    print("Warning: shapely not available, using grid sampling (less accurate)")

def dominant_region_area(pursuers, evader, alpha, circles=None, grid_res=0.05):
    """
    计算主导区域面积
    
    修复要点：
    1. 提高grid_res精度（0.2 -> 0.05）
    2. 优化采样范围
    3. 添加面积上限检查
    4. 提高shapely分辨率
    """
    if circles is None:
        circles = compute_all_circles(pursuers, evader, alpha)

    if not circles:
        return 0.0

    if SHAPELY_AVAILABLE:
        try:
            # 使用shapely精确计算
            circles_poly = []
            for c in circles:
                center = Point(c.cx, c.cy)
                circle = center.buffer(c.r, resolution=64)  # 提高分辨率从36到64
                circles_poly.append(circle)
            
            if not circles_poly:
                return 0.0
            
            # 计算所有圆的交集
            intersection = circles_poly[0]
            for poly in circles_poly[1:]:
                intersection = intersection.intersection(poly)
                if intersection.is_empty:
                    return 0.0
            
            area = intersection.area
            
            # 安全检查：面积不应超过最小圆的面积
            max_area = min(np.pi * c.r**2 for c in circles) * 1.1  # 留10%余量
            return min(area, max_area)
            
        except Exception as e:
            print(f"Shapely calculation failed: {e}, falling back to grid sampling")
            # 继续使用网格采样
    
    # 网格采样方法（备用）
    # 优化采样范围：仅在最小圆附近采样
    min_r = min(c.r for c in circles)
    all_x = [c.cx for c in circles] + [evader.x]
    all_y = [c.cy for c in circles] + [evader.y]
    
    # 缩小采样范围
    margin = min_r * 1.5  # 从 max_r+2 改为 min_r*1.5
    center_x = np.mean(all_x)
    center_y = np.mean(all_y)
    
    min_x = center_x - margin
    max_x = center_x + margin
    min_y = center_y - margin
    max_y = center_y + margin

    # 提高分辨率
    x = np.arange(min_x, max_x, grid_res)
    y = np.arange(min_y, max_y, grid_res)
    
    if len(x) == 0 or len(y) == 0:
        return 0.0
        
    X, Y = np.meshgrid(x, y)
    points = np.stack([X.ravel(), Y.ravel()], axis=1)

    inside = np.ones(len(points), dtype=bool)
    for circle in circles:
        dx = points[:,0] - circle.cx
        dy = points[:,1] - circle.cy
        inside &= (dx*dx + dy*dy <= circle.r*circle.r)

    area = np.sum(inside) * grid_res * grid_res
    
    # 安全检查
    max_area = min(np.pi * c.r**2 for c in circles) * 1.1
    return min(area, max_area)
