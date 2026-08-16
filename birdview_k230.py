"""K230 俯视图（IPM）映射示例。

将摄像头画面中的地面区域映射到按厘米标尺排列的俯视图。
所有会因车体、摄像头位置或视野变化而改变的参数均在文件顶部。
"""

import gc
import os
import time
import math

import cv2
import image
import ulab.numpy as np

from machine import UART, FPIOA

from media.sensor import Sensor
from media.display import Display
from media.media import MediaManager


# ================================ 用户参数 =================================
# ----------------------------- 车体与地面尺寸 ------------------------------
CAR_WIDTH_CM = 15
CAR_LENGTH_CM = 25

# 摄像头可见地面区域：以车头中心（也是摄像头中心）为距离参考。
GROUND_NEAR_DISTANCE_CM = 11.5        # 可见区域近端距车头。
GROUND_FAR_DISTANCE_CM = 60.5         # 可见区域远端距车头。
GROUND_NEAR_WIDTH_CM = 42             # 近端横向宽度。
GROUND_FAR_WIDTH_CM = 70              # 远端横向宽度。

# ------------------------------- 摄像头采集 -------------------------------
IMAGE_W = 160                          # 宽度建议为 16 的倍数。
IMAGE_H = 120
SENSOR_FPS = 30
CAMERA_HMIRROR = True
CAMERA_VFLIP = True

# 源图像中的四个地面角点，格式为 (x, y)，坐标原点在左上角。
# 顺序必须为：远端左、远端右、近端右、近端左。
# 默认使用整张 160x120 图像。若只映射其中一块地面 ROI，请按 LCD 画面调节。
SRC_FAR_LEFT = (0, 0)
SRC_FAR_RIGHT = (IMAGE_W - 1, 0)
SRC_NEAR_RIGHT = (IMAGE_W - 1, IMAGE_H - 1)
SRC_NEAR_LEFT = (0, IMAGE_H - 1)

# ------------------------------ 俯视图输出尺度 -----------------------------
# 输出平面覆盖的真实地面范围。前方范围必须包含远端距离；
# 向后范围用于在俯视图中完整显示小车模型。
BIRD_WORLD_WIDTH_CM = 80
BIRD_FORWARD_DISTANCE_CM = 60.5
BIRD_REAR_DISTANCE_CM = 25
BIRD_PIXELS_PER_CM = 2

# 在俯视图上绘制小车矩形。小车前沿（摄像头所在位置）距车头为 0 cm。
SHOW_CAR_MODEL = True
CAR_MODEL_GRAY = 255                  # 0 为黑，255 为白。
CAR_MODEL_FRONT_GRAY = 255
CAR_MODEL_THICKNESS = 1

# 实际轨迹圆弧：以“后轴中心”为运动参考点。
# 摄像头位于车头基准；车长 25 cm，后轴中心距车尾 6 cm，故为 19 cm。
REAR_AXLE_BEHIND_CAMERA_CM = CAR_LENGTH_CM - 6.0
WHEELBASE_CM = 14.3
# 绘制左 27° 到右 27°的候选圆弧，每 2° 一条。注意：右 26°、右 27°
# 超出当前实测范围，是按阿克曼几何模型外推的参考轨迹。
SHOW_ALL_TRAJECTORIES = True
TRAJECTORY_MIN_ANGLE_DEG = -27.0
TRAJECTORY_MAX_ANGLE_DEG = 27.0
TRAJECTORY_ANGLE_STEP_DEG = 2.0
# 候选轨迹只画短线，避免遮住道路；与当前道路中心线最接近的那条画成长线。
TRAJECTORY_SHORT_FORWARD_CM = 18
TRAJECTORY_SELECTED_FORWARD_CM = 60
TRAJECTORY_MAX_TURN_DEG = 85         # 小半径时避免画过半圆。
TRAJECTORY_GRAY = 120
TRAJECTORY_THICKNESS = 1
TRAJECTORY_SELECTED_GRAY = 255
TRAJECTORY_SELECTED_THICKNESS = 2

# 实测“真实 PWM 脉宽 -> 实际曲率”数据。
# 曲率单位 1/cm，右转为正、左转为负；按 PWM 从小到大排序。
STEERING_PWM_CURVATURE = (
    (1222,  0.033333), (1300,  0.026110), (1400,  0.017857),
    (1477,  0.010190), (1544,  0.003958), (1577,  0.002627),
    (1644, -0.003958), (1655, -0.004387), (1755, -0.007234),
    (1833, -0.016807), (1933, -0.023981), (2011, -0.029762),
    (2111, -0.036496),
)

# True：仅显示原始画面和四边形，方便标定 SRC_*；False：显示俯视图。
CALIBRATION_MODE = False
SOURCE_GUIDE_COLOR = (255, 0, 0)
SOURCE_GUIDE_THICKNESS = 1

# -------------------------------- LCD 显示 --------------------------------
DISPLAY_TYPE = Display.ST7701
DISPLAY_W = 800
DISPLAY_H = 480
DISPLAY_FPS = 30
DISPLAY_TO_IDE = True
# True 时按统一比例缩放并在 LCD 左右留黑边，保证车体和道路几何比例正确。
DISPLAY_KEEP_ASPECT = True

LOG_INTERVAL_FRAMES = 30              # 0 表示关闭日志。
GC_INTERVAL_FRAMES = 30               # 0 表示关闭主动 GC。

# ----------------------------- 俯视图巡线处理 -----------------------------
# 下面参数与 eight_neighbor_k230.py 的巡线处理含义一致。
LANE_WHITE_TRACK = True               # True：亮赛道、暗边界；False：黑线白底。
LANE_BIN_THRESHOLD = 60        # 固定二值化阈值，范围 0～254。
LANE_FILTER_ENABLE = False            # 逐像素滤波会降低帧率。
LANE_FILTER_FILL_BLACK_AT_WHITE_NEIGHBORS = 5
LANE_FILTER_REMOVE_WHITE_AT_WHITE_NEIGHBORS = 2
LANE_FRAME_BORDER_WIDTH = 2
LANE_SIDE_SEARCH_MARGIN = 2
# 俯视图中从车头前方多少厘米处开始寻找左右边界；
# 默认就是摄像头可见地面的近端位置。
LANE_START_DISTANCE_CM = GROUND_NEAR_DISTANCE_CM
LANE_EDGE_MEET_DISTANCE = 2
LANE_MAX_STEPS_MULTIPLIER = 3
# 虚线识别采用逐行扫描；原来的八邻域函数仍保留，其他功能不变。
LANE_SCAN_STEP_ROWS = 2
LANE_MARK_MIN_WIDTH_PX = 2
LANE_MARK_MAX_WIDTH_PX = 20
LANE_CENTER_EXCLUSION_PX = 5
LANE_FOV_MARGIN_PX = 2
LANE_TRACK_BASE_TOLERANCE_PX = 8
LANE_TRACK_GAP_EXPAND_PX = 0.5
LANE_TRACK_MAX_TOLERANCE_PX = 30
LANE_TRACK_SLOPE_SAMPLES = 6
LANE_MAX_DASH_GAP_CM = 20
# 实线偶尔漏掉一个采样点不能立即判成虚线。
LANE_DASH_MIN_GAP_ROWS = 5
LANE_DASH_MIN_GAP_COUNT = 2
LANE_DASH_SINGLE_LONG_GAP_ROWS = 12
LANE_DASH_MIN_MARK_ROWS = 4
LANE_MIN_OBSERVED_ROWS = 5
# 实线必须覆盖足够长的可视距离，并且线段内部不能过于零碎。
LANE_SOLID_MIN_SPAN_PERCENT = 60
LANE_SOLID_MIN_COVERAGE_PERCENT = 70
# 跨帧确认，避免一次反光或漏检导致实线/虚线状态跳变。
LANE_TYPE_CONFIRM_FRAMES = 3
LANE_TYPE_LOST_HOLD_FRAMES = 8
LANE_SHOW_BOUNDARY_MARKS = True
# 标注直接覆盖在识别到的边界上：虚线为黑色，实线为连续白色。
LANE_DASHED_MARK_GRAY = 0
LANE_SOLID_MARK_GRAY = 255
LANE_BOUNDARY_MARK_HALF_WIDTH = 0
LANE_DASH_DRAW_LENGTH_ROWS = 4
LANE_DASH_DRAW_GAP_ROWS = 4
LANE_SHOW_CENTER_LINE = True
LANE_CENTER_LINE_GRAY = 127

# --------------------------- MSPM0 舵机串口控制 ---------------------------
# UART2/IO5/IO6 已在本工程内检查，无其他设备占用。
# 若后续将这三个资源分配给别的设备，必须先改为 True，禁止重复初始化。
UART2_IO5_IO6_RESERVED_BY_OTHER_DEVICE = False
SERVO_UART_TX_PIN = 5                 # K230 IO5 -> MSPM0 PB16 (RX)
SERVO_UART_RX_PIN = 6                 # K230 IO6 <- MSPM0 PB15 (TX，可选)
SERVO_UART_BAUDRATE = 115200
SERVO_SEND_INTERVAL_FRAMES = 1         # 每处理 1 帧发送一次最新舵机角度。
SERVO_UART_TX_LOG = True              # 每次发送后打印十进制度数和原始 HEX。
SERVO_ANGLE_MIN = 63
SERVO_ANGLE_CENTER = 90
SERVO_ANGLE_MAX = 117

# 使用俯视图中心线进行前瞻控制；距离以车头/摄像头为参考。
CONTROL_LOOKAHEAD_DISTANCE_CM = 20
# ============================================================================


# 输出像素尺寸由真实尺寸与比例自动计算；通常无需改动。
BIRD_WORLD_DEPTH_CM = BIRD_FORWARD_DISTANCE_CM + BIRD_REAR_DISTANCE_CM
BIRD_W = int(BIRD_WORLD_WIDTH_CM * BIRD_PIXELS_PER_CM)
BIRD_H = int(BIRD_WORLD_DEPTH_CM * BIRD_PIXELS_PER_CM)
LANE_BORDER_MIN = LANE_SIDE_SEARCH_MARGIN
LANE_BORDER_MAX = BIRD_W - LANE_SIDE_SEARCH_MARGIN - 1
LANE_MAX_STEPS = BIRD_H * LANE_MAX_STEPS_MULTIPLIER
LANE_MAX_DASH_GAP_ROWS = max(
    1, int(LANE_MAX_DASH_GAP_CM * BIRD_PIXELS_PER_CM))
LANE_FAR_LEFT_X = (
    (BIRD_WORLD_WIDTH_CM - GROUND_FAR_WIDTH_CM) *
    BIRD_PIXELS_PER_CM / 2)
LANE_FAR_RIGHT_X = (
    (BIRD_WORLD_WIDTH_CM + GROUND_FAR_WIDTH_CM) *
    BIRD_PIXELS_PER_CM / 2)
LANE_NEAR_LEFT_X = (
    (BIRD_WORLD_WIDTH_CM - GROUND_NEAR_WIDTH_CM) *
    BIRD_PIXELS_PER_CM / 2)
LANE_NEAR_RIGHT_X = (
    (BIRD_WORLD_WIDTH_CM + GROUND_NEAR_WIDTH_CM) *
    BIRD_PIXELS_PER_CM / 2)

# 每项依次为：稳定类型、待确认类型、待确认帧数、连续丢失帧数。
LANE_TYPE_STATES = {
    "left": ["lost", None, 0, 0],
    "right": ["lost", None, 0, 0],
}
# 每侧调试信息依次为：原始类型、覆盖率、有效缺口数、最长缺口、跨度。
LANE_LAST_CLASSIFY_DEBUG = (
    ("lost", 0, 0, 0, 0),
    ("lost", 0, 0, 0, 0),
)


def clamp_servo_angle(angle):
    """将舵机角度安全转换为整数，并限制在 MSPM0 协议范围内。"""
    try:
        value = float(angle)
    except (TypeError, ValueError):
        return SERVO_ANGLE_CENTER
    # NaN 不等于自身；无穷大或异常大数也不允许直接发送。
    if value != value or value > 1000000 or value < -1000000:
        return SERVO_ANGLE_CENTER
    value = int(round(value))
    if value < SERVO_ANGLE_MIN:
        value = SERVO_ANGLE_MIN
    elif value > SERVO_ANGLE_MAX:
        value = SERVO_ANGLE_MAX
    return value


def build_servo_command(angle):
    """构造一个原始字节的 MSPM0 舵机角度命令。"""
    value = clamp_servo_angle(angle)
    return bytes((value,))


def send_servo_angle(uart, angle):
    """发送一个原始角度字节；返回实际发送的角度数值。"""
    value = clamp_servo_angle(angle)
    command = build_servo_command(value)
    written = uart.write(command)
    if SERVO_UART_TX_LOG:
        print("UART2 TX angle=%d raw=[%02X] written=%s" % (
            value, value, str(written)))
    return value


def init_servo_uart():
    """映射 IO5/IO6 并初始化 K230 UART2；冲突时拒绝重复使用。"""
    if UART2_IO5_IO6_RESERVED_BY_OTHER_DEVICE:
        raise RuntimeError("UART2 / IO5 / IO6 已被其他设备保留，禁止重复初始化")
    fpioa = FPIOA()
    fpioa.set_function(SERVO_UART_TX_PIN, fpioa.UART2_TXD)
    fpioa.set_function(SERVO_UART_RX_PIN, fpioa.UART2_RXD)
    return UART(UART.UART2, baudrate=SERVO_UART_BAUDRATE,
                bits=UART.EIGHTBITS, parity=UART.PARITY_NONE,
                stop=UART.STOPBITS_ONE)


def solve_linear_system(matrix, vector):
    """用高斯消元求解小型线性方程组，避免 getPerspectiveTransform 的栈开销。"""
    size = len(vector)
    augmented = [matrix[row][:] + [vector[row]] for row in range(size)]

    for column in range(size):
        pivot = column
        for row in range(column + 1, size):
            if abs(augmented[row][column]) > abs(augmented[pivot][column]):
                pivot = row
        if abs(augmented[pivot][column]) < 0.000001:
            raise ValueError("透视变换的四个点无效或共线")
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]

        pivot_value = augmented[column][column]
        for index in range(column, size + 1):
            augmented[column][index] /= pivot_value
        for row in range(size):
            if row == column:
                continue
            factor = augmented[row][column]
            for index in range(column, size + 1):
                augmented[row][index] -= factor * augmented[column][index]

    return [augmented[row][size] for row in range(size)]


def make_destination_points():
    """根据厘米参数计算四个点在俯视图中的目标像素坐标。"""
    def point(distance_cm, width_cm, is_right):
        x_cm = (BIRD_WORLD_WIDTH_CM + width_cm) / 2 if is_right else \
               (BIRD_WORLD_WIDTH_CM - width_cm) / 2
        # y=0 是最远处，y=BIRD_H 是小车后方；因此车头在下方而道路在上方。
        y_cm = BIRD_FORWARD_DISTANCE_CM - distance_cm
        return (x_cm * BIRD_PIXELS_PER_CM, y_cm * BIRD_PIXELS_PER_CM)

    return (
        point(GROUND_FAR_DISTANCE_CM, GROUND_FAR_WIDTH_CM, False),
        point(GROUND_FAR_DISTANCE_CM, GROUND_FAR_WIDTH_CM, True),
        point(GROUND_NEAR_DISTANCE_CM, GROUND_NEAR_WIDTH_CM, True),
        point(GROUND_NEAR_DISTANCE_CM, GROUND_NEAR_WIDTH_CM, False),
    )


def make_homography(source_points, destination_points):
    """计算 3×3 单应矩阵：源图像像素坐标 -> 俯视图像素坐标。"""
    matrix = []
    vector = []
    for (x, y), (u, v) in zip(source_points, destination_points):
        matrix.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        vector.append(u)
        matrix.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        vector.append(v)

    values = solve_linear_system(matrix, vector)
    return np.array([
        [values[0], values[1], values[2]],
        [values[3], values[4], values[5]],
        [values[6], values[7], 1.0],
    ], dtype=np.float)


def lane_make_binary(img):
    """使用固定阈值将俯视灰度图二值化。"""
    if LANE_WHITE_TRACK:
        img.binary([(LANE_BIN_THRESHOLD + 1, 255)])
    else:
        img.binary([(0, LANE_BIN_THRESHOLD)])


def lane_filter(img):
    """八邻域去噪；与原巡线程序相同，开启时会降低帧率。"""
    for y in range(1, BIRD_H - 1):
        for x in range(1, BIRD_W - 1):
            total = (
                img.get_pixel(x - 1, y - 1) + img.get_pixel(x, y - 1) +
                img.get_pixel(x + 1, y - 1) + img.get_pixel(x - 1, y) +
                img.get_pixel(x + 1, y) + img.get_pixel(x - 1, y + 1) +
                img.get_pixel(x, y + 1) + img.get_pixel(x + 1, y + 1)
            )
            pixel = img.get_pixel(x, y)
            if (total >= 255 * LANE_FILTER_FILL_BLACK_AT_WHITE_NEIGHBORS and
                    pixel == 0):
                img.set_pixel(x, y, 255)
            elif (total <= 255 * LANE_FILTER_REMOVE_WHITE_AT_WHITE_NEIGHBORS and
                    pixel == 255):
                img.set_pixel(x, y, 0)


def lane_draw_black_frame(img):
    """添加黑色边框，防止八邻域搜索越过图像边界。"""
    for y in range(BIRD_H):
        for offset in range(LANE_FRAME_BORDER_WIDTH):
            img.set_pixel(offset, y, 0)
            img.set_pixel(BIRD_W - 1 - offset, y, 0)
    for x in range(BIRD_W):
        for offset in range(LANE_FRAME_BORDER_WIDTH):
            img.set_pixel(x, offset, 0)


def lane_start_points(img, y):
    """在底部搜索离画面中心最近的左右边界起点。"""
    middle = BIRD_W // 2
    left = None
    right = None
    for x in range(middle, LANE_BORDER_MIN, -1):
        if img.get_pixel(x, y) == 255 and img.get_pixel(x - 1, y) == 0:
            left = (x, y)
            break
    for x in range(middle, LANE_BORDER_MAX):
        if img.get_pixel(x, y) == 255 and img.get_pixel(x + 1, y) == 0:
            right = (x, y)
            break
    return left, right


LANE_LEFT_SEEDS = ((0, 1), (-1, 1), (-1, 0), (-1, -1),
                   (0, -1), (1, -1), (1, 0), (1, 1))
LANE_RIGHT_SEEDS = ((0, 1), (1, 1), (1, 0), (1, -1),
                    (0, -1), (-1, -1), (-1, 0), (-1, 1))


def lane_next_edge_point(img, point, seeds):
    """在当前点周围按八邻域寻找下一处黑白边缘点。"""
    x, y = point
    candidates = []
    for index in range(8):
        x1 = x + seeds[index][0]
        y1 = y + seeds[index][1]
        x2 = x + seeds[(index + 1) & 7][0]
        y2 = y + seeds[(index + 1) & 7][1]
        if (x1 < 0 or x1 >= BIRD_W or y1 < 0 or y1 >= BIRD_H or
                x2 < 0 or x2 >= BIRD_W or y2 < 0 or y2 >= BIRD_H):
            continue
        if img.get_pixel(x1, y1) == 0 and img.get_pixel(x2, y2) == 255:
            candidates.append((x1, y1, index))
    if not candidates:
        return point, 0
    candidate = min(candidates, key=lambda item: item[1])
    return (candidate[0], candidate[1]), candidate[2]


def lane_trace_edges(img, left_start, right_start):
    """从两个底部起点向上追踪左右赛道边界。"""
    left_points = []
    right_points = []
    left = left_start
    right = right_start
    highest = BIRD_H - 1

    for _ in range(LANE_MAX_STEPS):
        left_points.append(left)
        new_left, left_direction = lane_next_edge_point(img, left, LANE_LEFT_SEEDS)
        if len(right_points) >= 2 and len(left_points) >= 3:
            if (right_points[-1] == right_points[-2] == right or
                    left_points[-1] == left_points[-2] == left_points[-3]):
                break
        if (abs(right[0] - left[0]) < LANE_EDGE_MEET_DISTANCE and
                abs(right[1] - left[1]) < LANE_EDGE_MEET_DISTANCE):
            highest = (right[1] + left[1]) // 2
            break
        if right[1] < left[1]:
            left = new_left
            continue
        if left_direction == 7 and right[1] > left[1]:
            left_points.pop()
        else:
            left = new_left
        right_points.append(right)
        right, _ = lane_next_edge_point(img, right, LANE_RIGHT_SEEDS)

    return left_points, right_points, highest


def lane_valid_x_bounds(y, top_y, bottom_y):
    """返回俯视图当前行中真实摄像头地面区域的左右界限。"""
    if bottom_y == top_y:
        return LANE_BORDER_MIN, LANE_BORDER_MAX
    ratio = (y - top_y) / (bottom_y - top_y)
    if ratio < 0:
        ratio = 0
    elif ratio > 1:
        ratio = 1
    left = LANE_FAR_LEFT_X + ratio * (
        LANE_NEAR_LEFT_X - LANE_FAR_LEFT_X)
    right = LANE_FAR_RIGHT_X + ratio * (
        LANE_NEAR_RIGHT_X - LANE_FAR_RIGHT_X)
    return (
        max(LANE_BORDER_MIN, int(round(left)) + LANE_FOV_MARGIN_PX),
        min(LANE_BORDER_MAX, int(round(right)) - LANE_FOV_MARGIN_PX),
    )


def lane_find_mark_run(img, y, x_begin, x_end, target_x, prefer_right):
    """在一行中寻找最佳标线游程，返回该游程的横向中点。"""
    if x_begin > x_end:
        return None

    # 默认亮赛道/暗边界时找黑色；反色模式下找二值化后的白色标线。
    mark_value = 0 if LANE_WHITE_TRACK else 255
    best_center = None
    best_score = None
    x = x_begin
    while x <= x_end:
        if img.get_pixel(x, y) != mark_value:
            x += 1
            continue

        run_begin = x
        while x <= x_end and img.get_pixel(x, y) == mark_value:
            x += 1
        run_width = x - run_begin
        if (run_width < LANE_MARK_MIN_WIDTH_PX or
                run_width > LANE_MARK_MAX_WIDTH_PX):
            continue

        center = (run_begin + x - 1) // 2
        if target_x is not None:
            score = abs(center - target_x)
        elif prefer_right:
            score = -center
        else:
            score = center
        if best_score is None or score < best_score:
            best_score = score
            best_center = center
    return best_center


def lane_history_prediction(history, y):
    """利用最近几个真实边界点预测当前行横坐标。"""
    if not history:
        return None
    last_y, last_x = history[-1]
    if len(history) < 2:
        return last_x
    first_y, first_x = history[0]
    if last_y == first_y:
        return last_x
    slope = (last_x - first_x) / (last_y - first_y)
    return last_x + slope * (y - last_y)


def lane_scan_boundary(img, top_y, bottom_y, is_left):
    """从近端向远端逐行扫描一侧实线或虚线。"""
    values = [None] * BIRD_H
    observed = [False] * BIRD_H
    history = []
    missing_rows = 0
    middle = BIRD_W // 2

    for y in range(bottom_y, top_y - 1, -LANE_SCAN_STEP_ROWS):
        valid_left, valid_right = lane_valid_x_bounds(
            y, top_y, bottom_y)
        if is_left:
            x_begin = valid_left
            x_end = min(
                valid_right, middle - LANE_CENTER_EXCLUSION_PX)
        else:
            x_begin = max(
                valid_left, middle + LANE_CENTER_EXCLUSION_PX)
            x_end = valid_right

        predicted_x = lane_history_prediction(history, y)
        candidate = lane_find_mark_run(
            img, y, x_begin, x_end, predicted_x, is_left)
        if candidate is not None and predicted_x is not None:
            tolerance = (
                LANE_TRACK_BASE_TOLERANCE_PX +
                missing_rows * LANE_TRACK_GAP_EXPAND_PX
            )
            tolerance = min(tolerance, LANE_TRACK_MAX_TOLERANCE_PX)
            if abs(candidate - predicted_x) > tolerance:
                candidate = None

        if candidate is None:
            missing_rows += LANE_SCAN_STEP_ROWS
            if missing_rows > LANE_MAX_DASH_GAP_ROWS:
                history = []
            continue

        values[y] = candidate
        observed[y] = True
        history.append((y, candidate))
        if len(history) > LANE_TRACK_SLOPE_SAMPLES:
            history.pop(0)
        missing_rows = 0

    return values, observed


def lane_endpoint_slope(values, observed, anchor, direction,
                        top_y, bottom_y):
    """估计边界端点附近的 dx/dy，用于短距离外推。"""
    other = anchor + direction
    farthest = None
    steps = 0
    while (top_y <= other <= bottom_y and
           steps < LANE_TRACK_SLOPE_SAMPLES):
        if observed[other] and values[other] is not None:
            farthest = other
        other += direction
        steps += 1
    if farthest is None:
        return 0.0
    return ((values[farthest] - values[anchor]) /
            (farthest - anchor))


def lane_fill_short_gaps(values, observed, top_y, bottom_y):
    """连接虚线内部空白，并有限外推画面首尾的短空白。"""
    known = [
        y for y in range(top_y, bottom_y + 1)
        if observed[y] and values[y] is not None
    ]
    if not known:
        return

    previous = known[0]
    for current in known[1:]:
        gap = current - previous - 1
        if 0 < gap <= LANE_MAX_DASH_GAP_ROWS:
            x0 = values[previous]
            x1 = values[current]
            for y in range(previous + 1, current):
                ratio = (y - previous) / (current - previous)
                values[y] = int(round(x0 + ratio * (x1 - x0)))
        previous = current

    first = known[0]
    first_slope = lane_endpoint_slope(
        values, observed, first, 1, top_y, bottom_y)
    for y in range(max(top_y, first - LANE_MAX_DASH_GAP_ROWS), first):
        values[y] = int(round(
            values[first] + first_slope * (y - first)))

    last = known[-1]
    last_slope = lane_endpoint_slope(
        values, observed, last, -1, top_y, bottom_y)
    last_y = min(bottom_y, last + LANE_MAX_DASH_GAP_ROWS)
    for y in range(last + 1, last_y + 1):
        values[y] = int(round(
            values[last] + last_slope * (y - last)))

    for y in range(top_y, bottom_y + 1):
        if values[y] is not None:
            values[y] = max(
                LANE_BORDER_MIN, min(LANE_BORDER_MAX, values[y]))


def lane_median(values):
    """计算小列表的中位数，避免依赖完整版 numpy。"""
    ordered = sorted(values)
    count = len(ordered)
    if count & 1:
        return ordered[count // 2]
    return (ordered[count // 2 - 1] + ordered[count // 2]) // 2


def lane_classify_boundary(observed, top_y, bottom_y):
    """分析一侧边界，返回类型和结构统计。

    返回值依次为：
      类型、观测覆盖率、有效内部缺口数、最长缺口、观测跨度。
    只有被足够长标线段夹住的内部空白才算虚线缺口，画面顶部和底部
    的空白不参与虚线判定。
    """
    observed_rows = [
        y for y in range(top_y, bottom_y + 1) if observed[y]
    ]
    if len(observed_rows) < LANE_MIN_OBSERVED_ROWS:
        return "lost", 0, 0, 0, 0

    total_span = max(
        1, bottom_y - top_y + LANE_SCAN_STEP_ROWS)
    observed_span = max(
        LANE_SCAN_STEP_ROWS,
        observed_rows[-1] - observed_rows[0] + LANE_SCAN_STEP_ROWS,
    )
    span_percent = min(
        100, int(round(observed_span * 100 / total_span)))
    coverage_percent = min(
        100,
        int(round(
            len(observed_rows) * LANE_SCAN_STEP_ROWS *
            100 / observed_span)),
    )

    segments = []
    segment_start = observed_rows[0]
    segment_end = observed_rows[0]
    for current in observed_rows[1:]:
        if current - segment_end <= LANE_SCAN_STEP_ROWS:
            segment_end = current
        else:
            segments.append((segment_start, segment_end))
            segment_start = current
            segment_end = current
    segments.append((segment_start, segment_end))

    # 只统计两边都具有足够长真实标线的内部缺口，排除孤立噪点。
    gap_count = 0
    longest_gap = 0
    for index in range(len(segments) - 1):
        left_segment = segments[index]
        right_segment = segments[index + 1]
        left_length = (
            left_segment[1] - left_segment[0] +
            LANE_SCAN_STEP_ROWS)
        right_length = (
            right_segment[1] - right_segment[0] +
            LANE_SCAN_STEP_ROWS)
        gap = (
            right_segment[0] - left_segment[1] -
            LANE_SCAN_STEP_ROWS)
        if (gap >= LANE_DASH_MIN_GAP_ROWS and
                left_length >= LANE_DASH_MIN_MARK_ROWS and
                right_length >= LANE_DASH_MIN_MARK_ROWS):
            gap_count += 1
            if gap > longest_gap:
                longest_gap = gap

    if (gap_count >= LANE_DASH_MIN_GAP_COUNT or
            longest_gap >= LANE_DASH_SINGLE_LONG_GAP_ROWS):
        boundary_type = "dashed"
    elif gap_count > 0:
        # 只有一个较短缺口时证据不足，交给跨帧状态继续保持原类型。
        boundary_type = "lost"
    elif (span_percent >= LANE_SOLID_MIN_SPAN_PERCENT and
          coverage_percent >= LANE_SOLID_MIN_COVERAGE_PERCENT):
        boundary_type = "solid"
    else:
        boundary_type = "lost"

    return (
        boundary_type,
        coverage_percent,
        gap_count,
        longest_gap,
        span_percent,
    )


def lane_stabilize_boundary_type(side, raw_type):
    """经过连续帧确认后更新一侧稳定类型。"""
    state = LANE_TYPE_STATES[side]
    stable_type = state[0]

    if raw_type == "lost":
        state[3] += 1
        state[1] = None
        state[2] = 0
        if (stable_type != "lost" and
                state[3] >= LANE_TYPE_LOST_HOLD_FRAMES):
            state[0] = "lost"
        return state[0]

    state[3] = 0
    if raw_type == stable_type:
        state[1] = None
        state[2] = 0
        return stable_type

    if state[1] == raw_type:
        state[2] += 1
    else:
        state[1] = raw_type
        state[2] = 1

    if state[2] >= LANE_TYPE_CONFIRM_FRAMES:
        state[0] = raw_type
        state[1] = None
        state[2] = 0
    return state[0]


def lane_draw_boundary_marks(img, border, boundary_type,
                             top_y, bottom_y):
    """在原边界上用细黑虚线或连续细白线标注识别结果。"""
    dash_cycle = LANE_DASH_DRAW_LENGTH_ROWS + LANE_DASH_DRAW_GAP_ROWS
    color = (LANE_SOLID_MARK_GRAY if boundary_type == "solid" else
             LANE_DASHED_MARK_GRAY)
    for y in range(top_y, bottom_y + 1):
        if boundary_type == "lost":
            continue
        if (boundary_type == "dashed" and
                (y - top_y) % dash_cycle >= LANE_DASH_DRAW_LENGTH_ROWS):
            continue
        x = border[y]
        if x is None:
            continue
        begin = max(0, x - LANE_BOUNDARY_MARK_HALF_WIDTH)
        end = min(BIRD_W - 1, x + LANE_BOUNDARY_MARK_HALF_WIDTH)
        for mark_x in range(begin, end + 1):
            img.set_pixel(mark_x, y, color)


def lane_process(img):
    """保留原二值化，增加实线/虚线扫描、补线和中心线计算。"""
    global LANE_LAST_CLASSIFY_DEBUG

    lane_make_binary(img)
    if LANE_FILTER_ENABLE:
        lane_filter(img)
    lane_draw_black_frame(img)

    start_y = lane_start_y()
    top_y = max(
        1,
        int((BIRD_FORWARD_DISTANCE_CM - GROUND_FAR_DISTANCE_CM) *
            BIRD_PIXELS_PER_CM),
    )
    left_border, left_observed = lane_scan_boundary(
        img, top_y, start_y, True)
    right_border, right_observed = lane_scan_boundary(
        img, top_y, start_y, False)

    left_count = sum(
        1 for y in range(top_y, start_y + 1) if left_observed[y])
    right_count = sum(
        1 for y in range(top_y, start_y + 1) if right_observed[y])

    left_debug = lane_classify_boundary(
        left_observed, top_y, start_y)
    right_debug = lane_classify_boundary(
        right_observed, top_y, start_y)
    LANE_LAST_CLASSIFY_DEBUG = (left_debug, right_debug)
    left_type = lane_stabilize_boundary_type(
        "left", left_debug[0])
    right_type = lane_stabilize_boundary_type(
        "right", right_debug[0])

    if (left_count < LANE_MIN_OBSERVED_ROWS or
            right_count < LANE_MIN_OBSERVED_ROWS):
        return None

    lane_fill_short_gaps(
        left_border, left_observed, top_y, start_y)
    lane_fill_short_gaps(
        right_border, right_observed, top_y, start_y)

    widths = []
    for y in range(top_y, start_y + 1):
        left = left_border[y]
        right = right_border[y]
        if left is not None and right is not None and right > left:
            widths.append(right - left)
    if not widths:
        return None
    nominal_width = lane_median(widths)

    centre_line = [0] * BIRD_H
    valid_rows = []
    for y in range(top_y, start_y + 1):
        left = left_border[y]
        right = right_border[y]
        if left is None and right is not None:
            left = right - nominal_width
            left_border[y] = left
        elif right is None and left is not None:
            right = left + nominal_width
            right_border[y] = right
        if left is None or right is None or right <= left:
            continue
        centre_line[y] = (left + right) // 2
        valid_rows.append(y)

    if not valid_rows or centre_line[start_y] == 0:
        return None
    top_y = valid_rows[0]
    if LANE_SHOW_BOUNDARY_MARKS:
        lane_draw_boundary_marks(
            img, left_border, left_type, top_y, start_y)
        lane_draw_boundary_marks(
            img, right_border, right_type, top_y, start_y)
    return top_y, centre_line, left_type, right_type


def lane_start_y():
    """将车头前方距离换算成俯视图的起始搜索行。"""
    y = int((BIRD_FORWARD_DISTANCE_CM - LANE_START_DISTANCE_CM) *
            BIRD_PIXELS_PER_CM)
    return max(1, min(BIRD_H - 2, y))


def steering_angle_from_centre_line(centre_line):
    """用 Pure Pursuit 根据俯视图中心线计算等效前轮转向角。

    正值为右转、负值为左转；车道中心线无效时返回 None。
    """
    target_y = int((BIRD_FORWARD_DISTANCE_CM - CONTROL_LOOKAHEAD_DISTANCE_CM) *
                   BIRD_PIXELS_PER_CM)
    if target_y < 0 or target_y >= BIRD_H:
        return None
    target_x = centre_line[target_y]
    if target_x == 0:
        return None

    lateral_cm = (target_x - BIRD_W // 2) / BIRD_PIXELS_PER_CM
    forward_cm = CONTROL_LOOKAHEAD_DISTANCE_CM + REAR_AXLE_BEHIND_CAMERA_CM
    distance_squared = lateral_cm * lateral_cm + forward_cm * forward_cm
    if distance_squared <= 0:
        return None
    curvature = 2.0 * lateral_cm / distance_squared
    return math.degrees(math.atan(WHEELBASE_CM * curvature))


def draw_car_model(img):
    """按真实车宽、车长在俯视灰度图下方绘制小车矩形和前沿标记。"""
    car_width_px = int(CAR_WIDTH_CM * BIRD_PIXELS_PER_CM)
    car_length_px = int(CAR_LENGTH_CM * BIRD_PIXELS_PER_CM)
    car_x = (BIRD_W - car_width_px) // 2
    car_y = int(BIRD_FORWARD_DISTANCE_CM * BIRD_PIXELS_PER_CM)
    img.draw_rectangle(car_x, car_y, car_width_px, car_length_px,
                       color=CAR_MODEL_GRAY, thickness=CAR_MODEL_THICKNESS)
    img.draw_line(car_x, car_y, car_x + car_width_px, car_y,
                  color=CAR_MODEL_FRONT_GRAY, thickness=CAR_MODEL_THICKNESS)


def curvature_from_pwm(pwm_us):
    """由实测表反查当前 PWM 对应的实际曲率；中间值做线性插值。"""
    if pwm_us <= STEERING_PWM_CURVATURE[0][0]:
        return STEERING_PWM_CURVATURE[0][1]
    if pwm_us >= STEERING_PWM_CURVATURE[-1][0]:
        return STEERING_PWM_CURVATURE[-1][1]
    for index in range(len(STEERING_PWM_CURVATURE) - 1):
        pwm0, curvature0 = STEERING_PWM_CURVATURE[index]
        pwm1, curvature1 = STEERING_PWM_CURVATURE[index + 1]
        if pwm0 <= pwm_us <= pwm1:
            ratio = (pwm_us - pwm0) / (pwm1 - pwm0)
            return curvature0 + ratio * (curvature1 - curvature0)
    return 0.0


def draw_predicted_trajectory(img, curvature, forward_cm, color, thickness):
    """根据实测 PWM 对应曲率，绘制后轴中心实际会走出的预测圆弧。"""
    rear_axle_y = int((BIRD_FORWARD_DISTANCE_CM + REAR_AXLE_BEHIND_CAMERA_CM) *
                      BIRD_PIXELS_PER_CM)
    rear_axle_x = BIRD_W // 2

    if abs(curvature) < 0.000001:
        end_y = rear_axle_y - int(forward_cm * BIRD_PIXELS_PER_CM)
        img.draw_line(rear_axle_x, rear_axle_y, rear_axle_x, end_y,
                      color=color, thickness=thickness)
        return

    radius_cm = 1.0 / curvature       # 右转为正，左转为负。
    max_arc_cm = min(forward_cm,
                     abs(radius_cm) * math.radians(TRAJECTORY_MAX_TURN_DEG))
    previous_x = rear_axle_x
    previous_y = rear_axle_y
    for distance_cm in range(1, int(max_arc_cm) + 1):
        theta = distance_cm / radius_cm
        lateral_cm = radius_cm * (1.0 - math.cos(theta))
        forward_cm = radius_cm * math.sin(theta)
        x = rear_axle_x + int(lateral_cm * BIRD_PIXELS_PER_CM)
        y = rear_axle_y - int(forward_cm * BIRD_PIXELS_PER_CM)
        if (0 <= previous_x < BIRD_W and 0 <= previous_y < BIRD_H and
                0 <= x < BIRD_W and 0 <= y < BIRD_H):
            img.draw_line(previous_x, previous_y, x, y,
                          color=color, thickness=thickness)
        previous_x = x
        previous_y = y


def draw_all_trajectories(img, target_angle_deg):
    """候选圆弧均为短线；离当前控制角度最近的候选线为长白线。"""
    count = int((TRAJECTORY_MAX_ANGLE_DEG - TRAJECTORY_MIN_ANGLE_DEG) /
                TRAJECTORY_ANGLE_STEP_DEG)
    selected_index = None
    if target_angle_deg is not None:
        selected_index = min(
            range(count + 1),
            key=lambda i: abs((TRAJECTORY_MIN_ANGLE_DEG +
                               i * TRAJECTORY_ANGLE_STEP_DEG) - target_angle_deg))
    for index in range(count + 1):
        angle_deg = TRAJECTORY_MIN_ANGLE_DEG + index * TRAJECTORY_ANGLE_STEP_DEG
        curvature = math.tan(math.radians(angle_deg)) / WHEELBASE_CM
        if index == selected_index:
            draw_predicted_trajectory(
                img, curvature, TRAJECTORY_SELECTED_FORWARD_CM,
                TRAJECTORY_SELECTED_GRAY, TRAJECTORY_SELECTED_THICKNESS)
        else:
            draw_predicted_trajectory(
                img, curvature, TRAJECTORY_SHORT_FORWARD_CM,
                TRAJECTORY_GRAY, TRAJECTORY_THICKNESS)


def draw_source_guides(img, source_points):
    """在原图上画出用于标定的四边形。"""
    for index in range(4):
        x1, y1 = source_points[index]
        x2, y2 = source_points[(index + 1) % 4]
        img.draw_line(x1, y1, x2, y2,
                      color=SOURCE_GUIDE_COLOR, thickness=SOURCE_GUIDE_THICKNESS)


def main():
    source_points = (SRC_FAR_LEFT, SRC_FAR_RIGHT, SRC_NEAR_RIGHT, SRC_NEAR_LEFT)
    destination_points = make_destination_points()
    homography = make_homography(source_points, destination_points)
    sensor = Sensor(width=IMAGE_W, height=IMAGE_H, fps=SENSOR_FPS)
    servo_uart = None

    try:
        sensor.reset()
        sensor.set_hmirror(CAMERA_HMIRROR)
        sensor.set_vflip(CAMERA_VFLIP)
        # OpenCV 透视变换使用 RGB888 数组，配置与提供的 OpenCV 例程一致。
        sensor.set_framesize(width=IMAGE_W, height=IMAGE_H)
        sensor.set_pixformat(Sensor.RGB888)

        Display.init(DISPLAY_TYPE, width=DISPLAY_W, height=DISPLAY_H,
                     fps=DISPLAY_FPS, to_ide=DISPLAY_TO_IDE)
        MediaManager.init()
        sensor.run()

        # 必须放在全部媒体初始化之后，避免摄像头或显示初始化覆盖 FPIOA。
        servo_uart = init_servo_uart()
        uart_fpioa = FPIOA()
        print("UART2 pin map: TX=IO%d RX=IO%d baud=%d" % (
            uart_fpioa.get_pin_num(uart_fpioa.UART2_TXD),
            uart_fpioa.get_pin_num(uart_fpioa.UART2_RXD),
            SERVO_UART_BAUDRATE))
        last_sent_servo_angle = send_servo_angle(
            servo_uart, SERVO_ANGLE_CENTER)  # 启动即回正。
        servo_send_frame_count = 0

        fps = time.clock()
        frame_count = 0
        while True:
            os.exitpoint()
            fps.tick()
            camera_img = sensor.snapshot()
            steering_angle = None

            if CALIBRATION_MODE:
                draw_source_guides(camera_img, source_points)
                output_img = camera_img
                status = "标定模式"
            else:
                camera_np = camera_img.to_numpy_ref()
                bird_np = cv2.warpPerspective(camera_np, homography, (BIRD_W, BIRD_H))
                bird_rgb = image.Image(BIRD_W, BIRD_H, image.RGB888,
                                       alloc=image.ALLOC_REF, data=bird_np)
                output_img = bird_rgb.to_grayscale()
                del bird_rgb

                result = lane_process(output_img)
                left_debug, right_debug = LANE_LAST_CLASSIFY_DEBUG
                left_raw, left_coverage, left_gaps, left_longest, left_span = (
                    left_debug)
                right_raw, right_coverage, right_gaps, right_longest, right_span = (
                    right_debug)
                if result is None:
                    status = (
                        "lane lost L=%s/%s C%d S%d G%d M%d "
                        "R=%s/%s C%d S%d G%d M%d" % (
                            LANE_TYPE_STATES["left"][0],
                            left_raw,
                            left_coverage,
                            left_span,
                            left_gaps,
                            left_longest,
                            LANE_TYPE_STATES["right"][0],
                            right_raw,
                            right_coverage,
                            right_span,
                            right_gaps,
                            right_longest,
                        )
                    )
                else:
                    top_y, centre_line, left_type, right_type = result
                    start_y = lane_start_y()
                    error = centre_line[start_y] - BIRD_W // 2
                    steering_angle = steering_angle_from_centre_line(centre_line)
                    if LANE_SHOW_CENTER_LINE:
                        for y in range(top_y, BIRD_H - 1):
                            if centre_line[y]:
                                output_img.set_pixel(centre_line[y], y,
                                                    LANE_CENTER_LINE_GRAY)
                    status = (
                        "L=%s/%s C%d S%d G%d M%d "
                        "R=%s/%s C%d S%d G%d M%d center=%d error=%d" % (
                            left_type,
                            left_raw,
                            left_coverage,
                            left_span,
                            left_gaps,
                            left_longest,
                            right_type,
                            right_raw,
                            right_coverage,
                            right_span,
                            right_gaps,
                            right_longest,
                            centre_line[start_y],
                            error,
                        )
                    )
                if SHOW_ALL_TRAJECTORIES:
                    draw_all_trajectories(output_img, steering_angle)
                if SHOW_CAR_MODEL:
                    draw_car_model(output_img)

            # 角度一旦变化就在当前图像循环立即发送。
            # 没有找到赛道时始终保持上一次有效角度，不主动发送 90 回正。
            if steering_angle is not None:
                desired_servo_angle = clamp_servo_angle(
                    SERVO_ANGLE_CENTER + steering_angle)
            else:
                desired_servo_angle = last_sent_servo_angle

            # 严格按图像处理帧计数，每帧发送一次最新角度。
            servo_send_frame_count += 1
            if servo_send_frame_count >= SERVO_SEND_INTERVAL_FRAMES:
                last_sent_servo_angle = send_servo_angle(
                    servo_uart, desired_servo_angle)
                servo_send_frame_count = 0

            # 等比例显示才能保持俯视图中的车体和道路尺寸比例。
            x_scale = DISPLAY_W / output_img.width()
            y_scale = DISPLAY_H / output_img.height()
            if DISPLAY_KEEP_ASPECT:
                display_scale = min(x_scale, y_scale)
                display_x = (DISPLAY_W - int(output_img.width() * display_scale)) // 2
                display_y = (DISPLAY_H - int(output_img.height() * display_scale)) // 2
                x_scale = display_scale
                y_scale = display_scale
            else:
                display_x = 0
                display_y = 0
            display_img = output_img.to_rgb565(
                x_scale=x_scale, y_scale=y_scale)
            Display.show_image(display_img, x=display_x, y=display_y)

            if output_img is not camera_img:
                del output_img
            del display_img
            del camera_img
            frame_count += 1
            if (LOG_INTERVAL_FRAMES > 0 and
                    frame_count % LOG_INTERVAL_FRAMES == 0):
                print("%s, servo=%d, fps=%.1f" % (
                    status, last_sent_servo_angle, fps.fps()))
            if (GC_INTERVAL_FRAMES > 0 and
                    frame_count % GC_INTERVAL_FRAMES == 0):
                gc.collect()
    except KeyboardInterrupt:
        print("用户停止")
    finally:
        if servo_uart is not None:
            try:
                send_servo_angle(servo_uart, SERVO_ANGLE_CENTER)
            except Exception:
                pass
        sensor.stop()
        Display.deinit()
        time.sleep_ms(50)
        MediaManager.deinit()


if __name__ == "__main__":
    main()
