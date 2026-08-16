# K230 车道巡线 —— 阿克曼小车纯视觉自主行驶

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Platform](https://img.shields.io/badge/Platform-K230%20CanMV-blue)

基于 **CanMV K230** 的纯视觉车道巡线程序，驱动**阿克曼结构小车**（MSPM0 下位机执行）。

K230 摄像头固定在车头，完成 IPM 俯视图标定后，纯视觉识别白底黑线双车道（中间虚线 + 两侧实线），输出车道中心线，通过 UART 向 MSPM0 发送舵角/速度控制帧，实现车道居中、路口转向、虚线超车和障碍物检测。

> **不依赖任何巡线传感器**——转向控制完全由摄像头视觉计算得出。

---

## ⚠️ 重要：阿克曼小车转向必须事先标定

**阿克曼小车的转向 PWM 脉冲数 ↔ 实际转角（度数）的关系，必须在实车上事先标定**，这是本程序能正确转向的前提：

1. **转向标定表**：`birdview_k230.py` 顶部的 `STEERING_PWM_CURVATURE` 是**实测标定数据**（PWM 脉宽 → 实际曲率 1/cm）。每辆车的转向舵机、连杆长度、阿克曼几何都不同，**换车架必须重新实测标定**，程序不会自动学习。
2. **标定方法**：架空前轮，给转向舵机发送不同 PWM 脉宽，用角度尺/量角器实测对应的前轮转角（或转弯半径→曲率），把测量结果填入 `STEERING_PWM_CURVATURE` 表。
3. **路口固定舵角**：`lane_autonomy_k230.py` 中 `INTERSECTION_LEFT_ANGLE` / `INTERSECTION_RIGHT_ANGLE` 是路口转弯的目标舵角，必须按实车标定结果修改（当前值 66 / 114 为示例）。
4. **舵角范围约定**：控制帧舵角 63 = 左 27°、90 = 直行、117 = 右 27°，与转向标定表一致（`clamp_servo_angle` 限幅）。

**在完成转向标定之前，请架空车轮测试，不要让驱动轮接触地面。**

---

## 目录

- [文件说明](#文件说明)
- [功能](#功能)
- [接线与固件](#接线与固件)
- [通信协议](#通信协议)
- [使用步骤](#使用步骤)
- [主要调参](#主要调参)
- [已知限制](#已知限制)
- [协议与致谢](#协议与致谢)

---

## 文件说明

| 文件 | 说明 |
| --- | --- |
| `lane_autonomy_k230.py` | **主程序**：双车道自主行驶（居中、路口、超车、障碍物） |
| `lane_follow_k230.py` | 基础车道巡线（仅车道居中，不含路口/超车） |
| `birdview_k230.py` | 俯视图（IPM）四点标定 + 转向标定表 + 阿克曼轨迹预测；同时是主程序的依赖模块 |
| `LANE_AUTONOMY_README.md` / `LANE_FOLLOW_README.md` | 各自的详细调参文档 |

三个 `.py` 需要放在 K230 的同一目录（`lane_autonomy_k230.py` / `lane_follow_k230.py` 都 `import birdview_k230`）。

## 功能

- 白底黑线赛道识别，左右边界实线/虚线自动分类；
- 默认沿右车道中心行驶；
- 十字路口按 `ROUTE_PLAN` 依次直行、左转、右转；
- 右车道存在障碍物且中线为虚线时，驶入左车道超车，确认越过后返回右车道；
- 实线处检测到障碍物时停车，不跨实线；
- K230 控制帧带 XOR 校验，MSPM0 超过 0.6 秒收不到有效帧会停车。

## 接线与固件

```
K230 IO5 (UART2 TX) ────►  MSPM0 PB16 (RX)
K230 IO6 (UART2 RX) ◄────  MSPM0 PB15 (TX，可不接)
K230 GND             ────  共地
```

串口：**115200、8N1**。MSPM0 选择 Task2（需要烧录支持 5 字节扩展协议的固件，旧单字节舵角命令仍兼容）。

## 通信协议

每帧 5 字节：

```text
AA  angle  speed  flags  checksum
```

- `angle`：目标舵角（63 = 左 27°、90 = 直行、117 = 右 27°）
- `speed`：速度百分比（0~70）
- `flags`：bit0 = 驱动使能
- `checksum = AA ^ angle ^ speed ^ flags`（XOR 校验）

## 使用步骤

1. **完成阿克曼转向标定**（见上文"重要"一节），把实测结果填入 `STEERING_PWM_CURVATURE`。
2. 把车架空，先不要让驱动轮接触地面。
3. 在 `birdview_k230.py` 中把 `CALIBRATION_MODE` 改为 `True`，调整 `SRC_*` 四点，使俯视图里的纵向胶带接近平行；然后改回 `False`。
4. 实测相邻车道边界距离，填写 `lane_autonomy_k230.py` 的 `LANE_WIDTH_CM`。
5. 三个 `.py` 一起放到 K230，运行后确认日志中：中间虚线侧显示 `dashed`、外侧实线显示 `solid`、无障碍物时 `obs=0`、正常车道 `conf > 0.45`。
6. 先以 `FOLLOW_SPEED_PERCENT = 15` 低速落地测试，再逐步提高。

## 主要调参

| 参数 | 说明 |
| --- | --- |
| `ROUTE_PLAN` | 路口动作序列，如 `("left",)` 或 `("right", "straight")` |
| `LANE_WIDTH_CM` | 最重要的几何参数（车道实际宽度） |
| `BLACK_LINE_MAX_GRAY` | 胶带二值化阈值 |
| `SOLID_MIN_COVERAGE` / `DASHED_*_COVERAGE` | 实线/虚线判定 |
| `INTERSECTION_*_FRAMES` | 路口状态机帧数（30 FPS 估计，按车速微调） |
| `INTERSECTION_LEFT_ANGLE` / `INTERSECTION_RIGHT_ANGLE` | **路口固定舵角（按实车标定修改）** |
| `OBSTACLE_MAX_GRAY` | 前车暗色区域检测阈值 |
| `OVERTAKE_*_FRAMES` | 超车状态机帧数 |
| `FOLLOW_SPEED_PERCENT` 等 | 各阶段速度（0~70） |

帧数参数会随速度、摄像头位置和场地尺寸改变，必须在实际赛道上低速标定。

## 已知限制

- **转向标定是硬前提**：`STEERING_PWM_CURVATURE` 是实测表，换车架/舵机必须重新标定；
- 摄像头安装位置或高度改变后，需重新做 IPM 四点标定和 `LANE_WIDTH_CM` 测量；
- 车道边界连续丢失 6 帧后停止电机（安全策略）。

## 协议与致谢

本项目以 **MIT 协议** 开源，详见 [LICENSE](LICENSE)。

- 本项目为课程设计/训练项目，非竞赛题解；
- 下位机为 MSPM0 阿克曼小车，舵机协议按实车标定。

> ⚠️ 这是学生项目。请仅作参考，并在自己的硬件上验证所有安全关键行为（转向限位、急停等）后再实际行驶。
