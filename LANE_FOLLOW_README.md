# K230 基础车道巡线

运行文件：[lane_follow_k230.py](lane_follow_k230.py)

当前阶段只实现车道居中，不包含路口、超车和障碍物。

## 支持的车道

- 左虚线、右实线；
- 左右两条实线；
- 左实线、右虚线也可以使用。

虚线缺口处通过另一条边界和 `LANE_WIDTH_CM` 推算中心。左右边界连续丢失 6 帧后停止电机。

## 使用步骤

1. 烧录已经编译好的 MSPM0 固件：
   `C:\Users\AA\Desktop\beiyong (chedao\CHENGGONG\Debug\CHENGGONG.out`
2. MSPM0 选择 Task2。
3. K230 中放入 `birdview_k230.py` 和 `lane_follow_k230.py`。
4. 先在 `birdview_k230.py` 中完成俯视图四点标定。
5. 测量两条车道边界之间的实际距离，填写 `LANE_WIDTH_CM`。
6. 第一次测试将 `DRIVE_SPEED_PERCENT` 设为 15，并架空车轮确认转向方向。

## 日志判断

正常情况下会看到以下模式之一：

- `dashed+solid`
- `solid+solid`
- `solid+dashed`

`conf` 是车道置信度。正常巡线通常应高于 `0.45`；如果长期偏低，优先调整：

1. `birdview_k230.py` 中的 `SRC_*` 四点；
2. `LANE_WIDTH_CM`；
3. `BLACK_LINE_MAX_GRAY`；
4. 摄像头曝光和赛道反光。

