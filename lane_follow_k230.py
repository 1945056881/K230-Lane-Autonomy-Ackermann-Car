"""K230 基础车道巡线。

只完成一个目标：车辆始终行驶在两条车道边界的中间。

支持：
    1. 左虚线 + 右实线；
    2. 左实线 + 右实线；
    3. 左实线 + 右虚线（同样可用）。

虚线断开时，根据另一条边界和已知车道宽度补出车道中心。
两侧边界连续丢失时停车，不包含路口、超车和障碍物逻辑。
"""

import gc
import os
import time

import cv2
import image

from machine import FPIOA
from media.sensor import Sensor
from media.display import Display
from media.media import MediaManager

import birdview_k230 as base


# ================================ 用户参数 =================================
# 实测两条相邻车道边界之间的距离。
LANE_WIDTH_CM = 22.0

# 正常巡线速度，范围 5~70；首次落地测试建议先设为 15。
DRIVE_SPEED_PERCENT = 20

# True：舵机和电机正常运行；False：只显示识别结果，电机保持停止。
DRIVE_ENABLE = True

# 白底黑胶带阈值。数值越大，灰色区域越容易被当作黑线。
BLACK_LINE_MAX_GRAY = 60

# 边界覆盖率分类，仅用于状态显示和调参。
SOLID_MIN_COVERAGE = 0.72
DASHED_MIN_COVERAGE = 0.12
DASHED_MAX_COVERAGE = 0.68

# 控制参数。
STEERING_SMOOTH_ALPHA = 0.38          # 越小越平稳，越大响应越快。
STEERING_MAX_STEP_DEG = 4.0           # 每帧最大舵角变化。
LANE_LOST_STOP_FRAMES = 6             # 连续低置信度帧数达到后停车。
MIN_DRIVE_CONFIDENCE = 0.20

# 显示和日志。
SHOW_LANE_CENTRE = True
LOG_INTERVAL_FRAMES = 15
# ============================================================================


BIRD_W = base.BIRD_W
BIRD_H = base.BIRD_H
PIXELS_PER_CM = base.BIRD_PIXELS_PER_CM
LANE_WIDTH_PX = int(LANE_WIDTH_CM * PIXELS_PER_CM + 0.5)
HALF_LANE_PX = LANE_WIDTH_PX // 2
LINE_MAX_WIDTH_PX = max(3, int(3.0 * PIXELS_PER_CM))
ROW_STEP = 2
FAR_SCAN_Y = max(2, int(
    (base.BIRD_FORWARD_DISTANCE_CM - base.GROUND_FAR_DISTANCE_CM) *
    PIXELS_PER_CM))
NEAR_SCAN_Y = base.lane_start_y()

CONTROL_HEADER = 0xAA
CONTROL_FLAG_DRIVE_ENABLE = 0x01


def clamp(value, low, high):
    if value < low:
        return low
    if value > high:
        return high
    return value


def build_control_frame(angle, speed_percent, drive_enable=True):
    """构造发给 MSPM0 的带校验控制帧。"""
    angle = base.clamp_servo_angle(angle)
    speed_percent = int(clamp(int(speed_percent), 0, 70))
    flags = CONTROL_FLAG_DRIVE_ENABLE if drive_enable else 0
    checksum = CONTROL_HEADER ^ angle ^ speed_percent ^ flags
    return bytes((CONTROL_HEADER, angle, speed_percent, flags, checksum))


def send_control(uart, angle, speed_percent, drive_enable=True):
    frame = build_control_frame(angle, speed_percent, drive_enable)
    uart.write(frame)
    return frame[1], frame[2], frame[3]


def black_runs(binary_img, y):
    """找出一行中的黑色线段，返回 (中心x, 宽度)。"""
    runs = []
    x = 1
    while x < BIRD_W - 1:
        if binary_img.get_pixel(x, y) != 0:
            x += 1
            continue
        start = x
        while x < BIRD_W - 1 and binary_img.get_pixel(x, y) == 0:
            x += 1
        runs.append(((start + x - 1) // 2, x - start))
    return runs


def nearest_line(runs, target_x, max_distance):
    best_x = None
    best_distance = max_distance + 1
    for center_x, width in runs:
        # 横向胶带或透视图外部的大片黑区不能当作纵向边界。
        if width > LINE_MAX_WIDTH_PX:
            continue
        distance = abs(center_x - target_x)
        if distance < best_distance:
            best_x = center_x
            best_distance = distance
    return best_x


def boundary_kind(coverage):
    if coverage >= SOLID_MIN_COVERAGE:
        return "solid"
    if DASHED_MIN_COVERAGE <= coverage <= DASHED_MAX_COVERAGE:
        return "dashed"
    return "missing"


def lane_mode(left_kind, right_kind):
    if left_kind == "solid" and right_kind == "solid":
        return "solid+solid"
    if left_kind == "dashed" and right_kind == "solid":
        return "dashed+solid"
    if left_kind == "solid" and right_kind == "dashed":
        return "solid+dashed"
    return left_kind + "+" + right_kind


def analyse_lane(binary_img, previous_centre_line=None):
    """提取两条边界和车道中心，允许其中一条边界间歇断开。"""
    # 亮赛道模式：白地为 255、黑胶带为 0。
    if base.LANE_WHITE_TRACK:
        binary_img.binary([(BLACK_LINE_MAX_GRAY + 1, 255)])
    else:
        binary_img.binary([(0, BLACK_LINE_MAX_GRAY)])

    centre_line = [0] * BIRD_H
    left_hits = 0
    right_hits = 0
    valid_rows = 0
    sampled_rows = 0

    if (previous_centre_line is not None and
            previous_centre_line[NEAR_SCAN_Y] != 0):
        predicted_center = previous_centre_line[NEAR_SCAN_Y]
    else:
        predicted_center = BIRD_W // 2

    for y in range(NEAR_SCAN_Y, FAR_SCAN_Y - 1, -ROW_STEP):
        sampled_rows += 1
        if (previous_centre_line is not None and
                previous_centre_line[y] != 0):
            predicted_center = int(
                0.65 * predicted_center +
                0.35 * previous_centre_line[y])

        runs = black_runs(binary_img, y)
        search_radius = int(LANE_WIDTH_PX * 0.60)
        left_x = nearest_line(
            runs, predicted_center - HALF_LANE_PX, search_radius)
        right_x = nearest_line(
            runs, predicted_center + HALF_LANE_PX, search_radius)

        center_candidates = []
        if left_x is not None:
            left_hits += 1
            # 只有左边界时：中心 = 左边界 + 半个车道宽。
            center_candidates.append(left_x + HALF_LANE_PX)
        if right_x is not None:
            right_hits += 1
            # 只有右边界时：中心 = 右边界 - 半个车道宽。
            center_candidates.append(right_x - HALF_LANE_PX)

        if center_candidates:
            measured_center = sum(center_candidates) // len(center_candidates)
            # 抑制将噪点误认成车道线后的瞬间跳变。
            measured_center = clamp(
                measured_center, predicted_center - 8, predicted_center + 8)
            predicted_center = int(
                0.55 * predicted_center + 0.45 * measured_center)
            predicted_center = int(clamp(
                predicted_center, 2, BIRD_W - 3))
            valid_rows += 1

        # 即使当前行处于虚线缺口，也保留由相邻行预测的中心。
        centre_line[y] = predicted_center

    # 补齐 ROW_STEP 跳过的行，Pure Pursuit 可以直接读取任意前瞻行。
    last_value = 0
    for y in range(FAR_SCAN_Y, NEAR_SCAN_Y + 1):
        if centre_line[y] != 0:
            last_value = centre_line[y]
        elif last_value != 0:
            centre_line[y] = last_value
    last_value = 0
    for y in range(NEAR_SCAN_Y, FAR_SCAN_Y - 1, -1):
        if centre_line[y] != 0:
            last_value = centre_line[y]
        elif last_value != 0:
            centre_line[y] = last_value

    divisor = sampled_rows if sampled_rows else 1
    left_coverage = left_hits / divisor
    right_coverage = right_hits / divisor
    confidence = valid_rows / divisor
    left_kind = boundary_kind(left_coverage)
    right_kind = boundary_kind(right_coverage)

    return {
        "centre_line": centre_line,
        "confidence": confidence,
        "left_coverage": left_coverage,
        "right_coverage": right_coverage,
        "left_kind": left_kind,
        "right_kind": right_kind,
        "mode": lane_mode(left_kind, right_kind),
    }


def smooth_steering(previous_angle, target_angle):
    """舵角低通滤波并限制单帧变化，减少虚线边缘造成的左右抖动。"""
    target_angle = float(base.clamp_servo_angle(target_angle))
    filtered = (
        float(previous_angle) +
        STEERING_SMOOTH_ALPHA * (target_angle - float(previous_angle)))
    delta = filtered - float(previous_angle)
    delta = clamp(delta, -STEERING_MAX_STEP_DEG, STEERING_MAX_STEP_DEG)
    return base.clamp_servo_angle(float(previous_angle) + delta)


def main():
    source_points = (
        base.SRC_FAR_LEFT,
        base.SRC_FAR_RIGHT,
        base.SRC_NEAR_RIGHT,
        base.SRC_NEAR_LEFT,
    )
    destination_points = base.make_destination_points()
    homography = base.make_homography(source_points, destination_points)
    sensor = Sensor(width=base.IMAGE_W, height=base.IMAGE_H,
                    fps=base.SENSOR_FPS)
    control_uart = None
    previous_centre_line = None
    last_angle = base.SERVO_ANGLE_CENTER
    lost_frames = 0

    try:
        sensor.reset()
        sensor.set_hmirror(base.CAMERA_HMIRROR)
        sensor.set_vflip(base.CAMERA_VFLIP)
        sensor.set_framesize(width=base.IMAGE_W, height=base.IMAGE_H)
        sensor.set_pixformat(Sensor.RGB888)

        Display.init(base.DISPLAY_TYPE, width=base.DISPLAY_W,
                     height=base.DISPLAY_H, fps=base.DISPLAY_FPS,
                     to_ide=base.DISPLAY_TO_IDE)
        MediaManager.init()
        sensor.run()

        control_uart = base.init_servo_uart()
        uart_map = FPIOA()
        print("lane follow UART2 TX=IO%d RX=IO%d" % (
            uart_map.get_pin_num(uart_map.UART2_TXD),
            uart_map.get_pin_num(uart_map.UART2_RXD)))
        send_control(control_uart, base.SERVO_ANGLE_CENTER, 0, False)

        fps = time.clock()
        frame_count = 0
        while True:
            os.exitpoint()
            fps.tick()
            camera_img = sensor.snapshot()

            if base.CALIBRATION_MODE:
                base.draw_source_guides(camera_img, source_points)
                output_img = camera_img
                last_angle, sent_speed, sent_flags = send_control(
                    control_uart, base.SERVO_ANGLE_CENTER, 0, False)
                status = "calibration"
            else:
                camera_np = camera_img.to_numpy_ref()
                bird_np = cv2.warpPerspective(
                    camera_np, homography, (BIRD_W, BIRD_H))
                bird_rgb = image.Image(
                    BIRD_W, BIRD_H, image.RGB888,
                    alloc=image.ALLOC_REF, data=bird_np)
                output_img = bird_rgb.to_grayscale()
                del bird_rgb

                lane = analyse_lane(output_img, previous_centre_line)
                previous_centre_line = lane["centre_line"]
                steering_delta = base.steering_angle_from_centre_line(
                    lane["centre_line"])

                if lane["confidence"] < MIN_DRIVE_CONFIDENCE:
                    lost_frames += 1
                else:
                    lost_frames = 0

                if steering_delta is not None:
                    target_angle = (
                        base.SERVO_ANGLE_CENTER + steering_delta)
                    last_angle = smooth_steering(
                        last_angle, target_angle)

                may_drive = (
                    DRIVE_ENABLE and
                    lost_frames < LANE_LOST_STOP_FRAMES)
                speed = DRIVE_SPEED_PERCENT if may_drive else 0
                last_angle, sent_speed, sent_flags = send_control(
                    control_uart, last_angle, speed, may_drive)

                if SHOW_LANE_CENTRE:
                    for y in range(FAR_SCAN_Y, NEAR_SCAN_Y + 1):
                        center_x = lane["centre_line"][y]
                        if center_x != 0:
                            output_img.set_pixel(
                                center_x, y, base.LANE_CENTER_LINE_GRAY)
                if base.SHOW_CAR_MODEL:
                    base.draw_car_model(output_img)

                status = (
                    "%s L=%s(%.2f) R=%s(%.2f) conf=%.2f lost=%d" % (
                        lane["mode"],
                        lane["left_kind"], lane["left_coverage"],
                        lane["right_kind"], lane["right_coverage"],
                        lane["confidence"], lost_frames))

            x_scale = base.DISPLAY_W / output_img.width()
            y_scale = base.DISPLAY_H / output_img.height()
            if base.DISPLAY_KEEP_ASPECT:
                display_scale = min(x_scale, y_scale)
                display_x = (
                    base.DISPLAY_W -
                    int(output_img.width() * display_scale)) // 2
                display_y = (
                    base.DISPLAY_H -
                    int(output_img.height() * display_scale)) // 2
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
                print("%s angle=%d speed=%d flags=%02X fps=%.1f" % (
                    status, last_angle, sent_speed, sent_flags, fps.fps()))
            if (base.GC_INTERVAL_FRAMES > 0 and
                    frame_count % base.GC_INTERVAL_FRAMES == 0):
                gc.collect()

    except KeyboardInterrupt:
        print("lane follow stopped")
    finally:
        if control_uart is not None:
            try:
                send_control(
                    control_uart, base.SERVO_ANGLE_CENTER, 0, False)
            except Exception:
                pass
        sensor.stop()
        Display.deinit()
        time.sleep_ms(50)
        MediaManager.deinit()


if __name__ == "__main__":
    main()
