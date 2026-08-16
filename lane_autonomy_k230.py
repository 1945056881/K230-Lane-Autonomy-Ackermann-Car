"""K230 双车道自主行驶：右车道、路口转向与虚线超车。

赛道假设：
    * 白色地面、黑色胶带；
    * 双向/双车道道路，中间为虚线，两侧为实线；
    * 摄像头固定在车头，先由 birdview_k230.py 完成 IPM 标定；
    * K230 UART2(IO5/IO6) 连接 MSPM0 UART2(PB16/PB15)。

运行前请先完成本文件“用户参数”和 birdview_k230.py 顶部四点标定。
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
# 真实车道宽度。图片中的两条纵向相邻边界之间距离应填在这里。
LANE_WIDTH_CM = 22.0

# 路口依次执行的方向；可只保留一个，例如 ("left",)。
ROUTE_PLAN = ("straight", "left", "right")

# 行驶速度（MSPM0 PWM 百分比，固件限制为 0~70）。
FOLLOW_SPEED_PERCENT = 28
INTERSECTION_SPEED_PERCENT = 20
OVERTAKE_SPEED_PERCENT = 32

# 黑线/障碍物阈值。数值越大，越暗的区域越容易被判为目标。
BLACK_LINE_MAX_GRAY = 60
OBSTACLE_MAX_GRAY = 95

# 边界分类：覆盖率高为实线，中等覆盖率为虚线。
SOLID_MIN_COVERAGE = 0.72
DASHED_MIN_COVERAGE = 0.12
DASHED_MAX_COVERAGE = 0.68

# 路口状态机（按 30 FPS 估计，实车应按速度微调）。
INTERSECTION_CONFIRM_FRAMES = 3
INTERSECTION_APPROACH_FRAMES = 12
INTERSECTION_STRAIGHT_FRAMES = 32
INTERSECTION_LEFT_FRAMES = 54
INTERSECTION_RIGHT_FRAMES = 38
INTERSECTION_LEFT_ANGLE = 66
INTERSECTION_RIGHT_ANGLE = 114
REACQUIRE_STABLE_FRAMES = 8
INTERSECTION_COOLDOWN_FRAMES = 75

# 超车状态机。
OBSTACLE_CONFIRM_FRAMES = 3
OVERTAKE_SHIFT_FRAMES = 28
OVERTAKE_MIN_PASS_FRAMES = 40
OVERTAKE_CLEAR_FRAMES = 12
OVERTAKE_RETURN_FRAMES = 28
OVERTAKE_COOLDOWN_FRAMES = 90

# 安全策略。
LANE_LOST_STOP_FRAMES = 6
UART_LOG_INTERVAL_FRAMES = 30
SHOW_TARGET_LINE = True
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
INTERSECTION_GAP_ROWS = max(3, int(7.0 * PIXELS_PER_CM / ROW_STEP))
CONTROL_HEADER = 0xAA
CONTROL_FLAG_DRIVE_ENABLE = 0x01


def clamp(value, low, high):
    if value < low:
        return low
    if value > high:
        return high
    return value


def build_control_frame(angle, speed_percent, drive_enable=True):
    """构造 AA + 舵角 + 速度 + 标志 + XOR 校验的 5 字节控制帧。"""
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
    """返回一行中所有黑色短线段的 (中心x, 宽度)。"""
    runs = []
    x = 1
    while x < BIRD_W - 1:
        if binary_img.get_pixel(x, y) != 0:
            x += 1
            continue
        start = x
        while x < BIRD_W - 1 and binary_img.get_pixel(x, y) == 0:
            x += 1
        width = x - start
        runs.append(((start + x - 1) // 2, width))
    return runs


def nearest_run(runs, target_x, max_distance):
    best = None
    best_distance = max_distance + 1
    for center_x, width in runs:
        if width > LINE_MAX_WIDTH_PX:
            continue
        distance = abs(center_x - target_x)
        if distance < best_distance:
            best = center_x
            best_distance = distance
    return best


def boundary_kind(coverage):
    if coverage >= SOLID_MIN_COVERAGE:
        return "solid"
    if DASHED_MIN_COVERAGE <= coverage <= DASHED_MAX_COVERAGE:
        return "dashed"
    return "missing"


def analyse_right_lane(binary_img, previous_line=None):
    """扫描纵向黑线，估计右车道中心、实虚线类型和十字路口。

    previous_line 始终表示“道路右车道中心”，即使车辆正在左车道超车，
    也持续跟踪同一条参考车道，便于安全返回。
    """
    base.lane_make_binary(binary_img)

    centre_line = [0] * BIRD_H
    left_hits = 0
    right_hits = 0
    valid_rows = 0
    sampled_rows = 0
    both_missing_streak = 0
    max_both_missing_streak = 0

    if previous_line is not None and previous_line[NEAR_SCAN_Y] != 0:
        predicted_center = previous_line[NEAR_SCAN_Y]
    else:
        predicted_center = BIRD_W // 2

    for y in range(NEAR_SCAN_Y, FAR_SCAN_Y - 1, -ROW_STEP):
        sampled_rows += 1
        if previous_line is not None and previous_line[y] != 0:
            # 上一帧提供绝对先验；当前行之间仍允许平滑移动。
            predicted_center = int(
                0.65 * predicted_center + 0.35 * previous_line[y])

        runs = black_runs(binary_img, y)
        search_radius = int(LANE_WIDTH_PX * 0.58)
        left_x = nearest_run(
            runs, predicted_center - HALF_LANE_PX, search_radius)
        right_x = nearest_run(
            runs, predicted_center + HALF_LANE_PX, search_radius)

        estimates = []
        if left_x is not None:
            left_hits += 1
            estimates.append(left_x + HALF_LANE_PX)
        if right_x is not None:
            right_hits += 1
            estimates.append(right_x - HALF_LANE_PX)

        if estimates:
            measured_center = sum(estimates) // len(estimates)
            # 限制相邻扫描行的跳变，避免把横向路口线当成纵向边界。
            measured_center = clamp(
                measured_center, predicted_center - 8, predicted_center + 8)
            predicted_center = int(
                0.55 * predicted_center + 0.45 * measured_center)
            predicted_center = int(clamp(predicted_center, 2, BIRD_W - 3))
            centre_line[y] = predicted_center
            valid_rows += 1
            both_missing_streak = 0
        else:
            # 短暂缺线时用上一行推算，但不计入视觉置信度。
            centre_line[y] = predicted_center
            both_missing_streak += 1
            if both_missing_streak > max_both_missing_streak:
                max_both_missing_streak = both_missing_streak

    # 补齐未采样行，Pure Pursuit 可直接索引任意前瞻距离。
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

    # 十字路口的关键特征：近处仍有车道，前方出现“两侧同时断开”的宽缺口。
    intersection = (
        max_both_missing_streak >= INTERSECTION_GAP_ROWS and
        valid_rows >= max(4, sampled_rows // 5))

    return {
        "centre_line": centre_line,
        "confidence": confidence,
        "left_coverage": left_coverage,
        "right_coverage": right_coverage,
        "left_kind": boundary_kind(left_coverage),
        "right_kind": boundary_kind(right_coverage),
        "intersection": intersection,
        "gap_rows": max_both_missing_streak,
    }


def detect_obstacle(gray_img, right_lane_line):
    """检测右车道内部的连续暗色物体，边界胶带不进入检测走廊。"""
    y_near = int(
        (base.BIRD_FORWARD_DISTANCE_CM - 16.0) * PIXELS_PER_CM)
    y_far = int(
        (base.BIRD_FORWARD_DISTANCE_CM - 42.0) * PIXELS_PER_CM)
    y_near = int(clamp(y_near, 1, NEAR_SCAN_Y))
    y_far = int(clamp(y_far, FAR_SCAN_Y, y_near - 1))
    half_corridor = max(4, int(LANE_WIDTH_PX * 0.27))

    dark_count = 0
    occupied_rows = 0
    min_dark_x = BIRD_W
    max_dark_x = 0

    for y in range(y_far, y_near + 1, 2):
        if right_lane_line is not None and right_lane_line[y] != 0:
            center_x = right_lane_line[y]
        else:
            center_x = BIRD_W // 2
        row_dark = 0
        x0 = int(clamp(center_x - half_corridor, 1, BIRD_W - 2))
        x1 = int(clamp(center_x + half_corridor, 1, BIRD_W - 2))
        for x in range(x0, x1 + 1, 2):
            if gray_img.get_pixel(x, y) <= OBSTACLE_MAX_GRAY:
                row_dark += 1
                dark_count += 1
                if x < min_dark_x:
                    min_dark_x = x
                if x > max_dark_x:
                    max_dark_x = x
        if row_dark >= 3:
            occupied_rows += 1

    return (
        dark_count >= 22 and
        occupied_rows >= 4 and
        (max_dark_x - min_dark_x) >= 6)


def shifted_line(centre_line, offset_px):
    result = [0] * BIRD_H
    for y in range(BIRD_H):
        if centre_line[y] != 0:
            result[y] = int(clamp(
                centre_line[y] + offset_px, 1, BIRD_W - 2))
    return result


class DrivePlanner:
    FOLLOW = "follow-right"
    APPROACH = "approach-cross"
    TURN = "cross-manoeuvre"
    REACQUIRE = "reacquire"
    SHIFT_LEFT = "overtake-left"
    PASS = "overtake-pass"
    RETURN_RIGHT = "return-right"

    def __init__(self):
        self.state = self.FOLLOW
        self.state_frames = 0
        self.route_index = 0
        self.route_action = ROUTE_PLAN[0] if ROUTE_PLAN else "straight"
        self.intersection_count = 0
        self.intersection_cooldown = 0
        self.obstacle_count = 0
        self.clear_count = 0
        self.overtake_cooldown = 0
        self.reacquire_count = 0

    def set_state(self, state):
        if state != self.state:
            self.state = state
            self.state_frames = 0
            self.clear_count = 0
            self.reacquire_count = 0
        else:
            self.state_frames += 1

    def next_route_action(self):
        if not ROUTE_PLAN:
            return "straight"
        action = ROUTE_PLAN[self.route_index % len(ROUTE_PLAN)]
        self.route_index += 1
        if action not in ("straight", "left", "right"):
            return "straight"
        return action

    def update(self, lane, obstacle):
        if self.intersection_cooldown > 0:
            self.intersection_cooldown -= 1
        if self.overtake_cooldown > 0:
            self.overtake_cooldown -= 1

        if lane["intersection"]:
            self.intersection_count += 1
        else:
            self.intersection_count = 0

        if obstacle:
            self.obstacle_count += 1
            self.clear_count = 0
        else:
            self.obstacle_count = 0
            self.clear_count += 1

        speed = FOLLOW_SPEED_PERCENT
        offset_px = 0
        override_angle = None

        if self.state == self.FOLLOW:
            if (self.intersection_count >= INTERSECTION_CONFIRM_FRAMES and
                    self.intersection_cooldown == 0):
                self.route_action = self.next_route_action()
                self.set_state(self.APPROACH)
                speed = INTERSECTION_SPEED_PERCENT
            elif (self.obstacle_count >= OBSTACLE_CONFIRM_FRAMES and
                  self.overtake_cooldown == 0):
                if lane["left_kind"] == "dashed":
                    self.set_state(self.SHIFT_LEFT)
                    speed = OVERTAKE_SPEED_PERCENT
                else:
                    # 实线禁止超车；在障碍物前停车等待。
                    speed = 0
            else:
                self.state_frames += 1

        elif self.state == self.APPROACH:
            speed = INTERSECTION_SPEED_PERCENT
            if self.state_frames >= INTERSECTION_APPROACH_FRAMES:
                self.set_state(self.TURN)
            else:
                self.state_frames += 1

        elif self.state == self.TURN:
            speed = INTERSECTION_SPEED_PERCENT
            if self.route_action == "left":
                override_angle = INTERSECTION_LEFT_ANGLE
                duration = INTERSECTION_LEFT_FRAMES
            elif self.route_action == "right":
                override_angle = INTERSECTION_RIGHT_ANGLE
                duration = INTERSECTION_RIGHT_FRAMES
            else:
                override_angle = base.SERVO_ANGLE_CENTER
                duration = INTERSECTION_STRAIGHT_FRAMES
            if self.state_frames >= duration:
                self.set_state(self.REACQUIRE)
            else:
                self.state_frames += 1

        elif self.state == self.REACQUIRE:
            speed = INTERSECTION_SPEED_PERCENT
            if lane["confidence"] >= 0.45 and not lane["intersection"]:
                self.reacquire_count += 1
            else:
                self.reacquire_count = 0
            if self.reacquire_count >= REACQUIRE_STABLE_FRAMES:
                self.intersection_cooldown = INTERSECTION_COOLDOWN_FRAMES
                self.set_state(self.FOLLOW)
            else:
                self.state_frames += 1

        elif self.state == self.SHIFT_LEFT:
            speed = OVERTAKE_SPEED_PERCENT
            ratio = min(1.0, self.state_frames / OVERTAKE_SHIFT_FRAMES)
            offset_px = int(-LANE_WIDTH_PX * ratio)
            if self.state_frames >= OVERTAKE_SHIFT_FRAMES:
                self.set_state(self.PASS)
            else:
                self.state_frames += 1

        elif self.state == self.PASS:
            speed = OVERTAKE_SPEED_PERCENT
            offset_px = -LANE_WIDTH_PX
            if (self.state_frames >= OVERTAKE_MIN_PASS_FRAMES and
                    self.clear_count >= OVERTAKE_CLEAR_FRAMES and
                    lane["right_kind"] == "dashed"):
                self.set_state(self.RETURN_RIGHT)
            else:
                self.state_frames += 1

        elif self.state == self.RETURN_RIGHT:
            speed = OVERTAKE_SPEED_PERCENT
            ratio = min(1.0, self.state_frames / OVERTAKE_RETURN_FRAMES)
            offset_px = int(-LANE_WIDTH_PX * (1.0 - ratio))
            if self.state_frames >= OVERTAKE_RETURN_FRAMES:
                self.overtake_cooldown = OVERTAKE_COOLDOWN_FRAMES
                self.set_state(self.FOLLOW)
            else:
                self.state_frames += 1

        return {
            "speed": speed,
            "offset_px": offset_px,
            "override_angle": override_angle,
            "state": self.state,
            "route": self.route_action,
        }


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
    planner = DrivePlanner()
    previous_right_line = None
    lost_frames = 0
    last_angle = base.SERVO_ANGLE_CENTER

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
        pin_map = FPIOA()
        print("lane autonomy UART2 TX=IO%d RX=IO%d" % (
            pin_map.get_pin_num(pin_map.UART2_TXD),
            pin_map.get_pin_num(pin_map.UART2_RXD)))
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
                lane = None
                obstacle = False
                command = {"state": "calibration", "route": "-"}
            else:
                camera_np = camera_img.to_numpy_ref()
                bird_np = cv2.warpPerspective(
                    camera_np, homography, (BIRD_W, BIRD_H))
                bird_rgb = image.Image(
                    BIRD_W, BIRD_H, image.RGB888,
                    alloc=image.ALLOC_REF, data=bird_np)
                output_img = bird_rgb.to_grayscale()
                del bird_rgb

                # 障碍物必须在二值化前检测；使用上一帧右车道中心作走廊。
                obstacle = detect_obstacle(output_img, previous_right_line)
                lane = analyse_right_lane(output_img, previous_right_line)
                previous_right_line = lane["centre_line"]
                command = planner.update(lane, obstacle)

                target_line = shifted_line(
                    lane["centre_line"], command["offset_px"])
                steering_delta = base.steering_angle_from_centre_line(
                    target_line)

                if lane["confidence"] < 0.20:
                    lost_frames += 1
                else:
                    lost_frames = 0

                if command["override_angle"] is not None:
                    desired_angle = command["override_angle"]
                elif steering_delta is not None:
                    desired_angle = base.SERVO_ANGLE_CENTER + steering_delta
                else:
                    desired_angle = last_angle

                speed = command["speed"]
                if (lost_frames >= LANE_LOST_STOP_FRAMES and
                        command["state"] not in (
                            DrivePlanner.TURN, DrivePlanner.REACQUIRE)):
                    speed = 0

                last_angle, sent_speed, sent_flags = send_control(
                    control_uart, desired_angle, speed, speed > 0)

                if SHOW_TARGET_LINE:
                    for y in range(FAR_SCAN_Y, NEAR_SCAN_Y + 1):
                        if target_line[y] != 0:
                            output_img.set_pixel(
                                target_line[y], y, base.LANE_CENTER_LINE_GRAY)
                if base.SHOW_ALL_TRAJECTORIES:
                    base.draw_all_trajectories(
                        output_img,
                        float(last_angle - base.SERVO_ANGLE_CENTER))
                if base.SHOW_CAR_MODEL:
                    base.draw_car_model(output_img)

                status = (
                    "%s route=%s L=%s(%.2f) R=%s(%.2f) "
                    "conf=%.2f obs=%d gap=%d" % (
                        command["state"], command["route"],
                        lane["left_kind"], lane["left_coverage"],
                        lane["right_kind"], lane["right_coverage"],
                        lane["confidence"], 1 if obstacle else 0,
                        lane["gap_rows"]))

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
            if (UART_LOG_INTERVAL_FRAMES > 0 and
                    frame_count % UART_LOG_INTERVAL_FRAMES == 0):
                print("%s angle=%d speed=%d flags=%02X fps=%.1f" % (
                    status, last_angle, sent_speed, sent_flags, fps.fps()))
            if (base.GC_INTERVAL_FRAMES > 0 and
                    frame_count % base.GC_INTERVAL_FRAMES == 0):
                gc.collect()

    except KeyboardInterrupt:
        print("lane autonomy stopped")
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
