# K230 双车道自主行驶

主程序：[lane_autonomy_k230.py](lane_autonomy_k230.py)  
俯视标定：[birdview_k230.py](birdview_k230.py)

## 已实现

- 白底黑线赛道识别；
- 左右边界实线/虚线分类；
- 默认沿右车道中心行驶；
- 十字路口按 `ROUTE_PLAN` 依次直行、左转、右转；
- 右车道存在障碍物且中线为虚线时，驶入左车道超车，确认越过后返回右车道；
- 实线处检测到障碍物时停车，不跨实线；
- K230 控制帧带 XOR 校验，MSPM0 超过 0.6 秒收不到有效帧会停车。

## 接线和固件

- K230 IO5(TX) -> MSPM0 PB16(RX)
- K230 IO6(RX) <- MSPM0 PB15(TX，可不接)
- 两块板必须共地
- 串口：115200、8N1
- MSPM0 选择 Task2

MSPM0 固件位于：

`C:\Users\AA\Desktop\beiyong (chedao\CHENGGONG`

需要重新编译并烧录，因为旧的单字节舵机协议已经扩展为：

`AA angle speed flags checksum`

其中 `checksum = AA ^ angle ^ speed ^ flags`。旧的 `63~117` 单字节舵角命令仍兼容。

## 第一次运行顺序

1. 把车架空，先不要让驱动轮接触地面。
2. 在 `birdview_k230.py` 中把 `CALIBRATION_MODE` 改为 `True`，调整 `SRC_*` 四点，使俯视图里的纵向胶带接近平行。
3. 将 `CALIBRATION_MODE` 改回 `False`。
4. 实测相邻车道边界距离，填写 `lane_autonomy_k230.py` 的 `LANE_WIDTH_CM`。
5. 将 `birdview_k230.py` 与 `lane_autonomy_k230.py` 一起放到 K230，运行后确认日志中：
   - 中间虚线侧显示 `dashed`；
   - 外侧实线显示 `solid`；
   - 无障碍物时 `obs=0`；
   - 正常车道的 `conf` 通常大于 `0.45`。
6. 先以 `FOLLOW_SPEED_PERCENT = 15` 低速落地测试，再逐步提高。

## 主要调参

- `ROUTE_PLAN`：路口动作，例如 `("left",)` 或 `("right", "straight")`。
- `LANE_WIDTH_CM`：最重要的几何参数。
- `BLACK_LINE_MAX_GRAY`：胶带二值化阈值。
- `SOLID_MIN_COVERAGE`、`DASHED_*_COVERAGE`：实虚线判定。
- `INTERSECTION_*_FRAMES`：从发现路口到进入、转向和直行的持续帧数。
- `INTERSECTION_LEFT_ANGLE`、`INTERSECTION_RIGHT_ANGLE`：路口固定舵角。
- `OBSTACLE_MAX_GRAY`：前车暗色区域检测阈值。
- `OVERTAKE_*_FRAMES`：换道、通过和返回持续帧数。

帧数参数会随速度、摄像头位置和场地尺寸改变，必须在实际赛道上低速标定。

