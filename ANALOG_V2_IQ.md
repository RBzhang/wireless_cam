# 模拟 v2 接收机：图像与原始 IQ 同帧保存

[`pm_rx_analog_v2_iq_gui.grc`](pm_rx_analog_v2_iq_gui.grc) 是独立于现有
`pm_rx_analog_v2_gui.grc` 的接收流图。它沿用模拟 v2 的 Barker-13 帧头、
九级校准和 12 组 Barker-7 解码，并从 USRP RX 输出另接一条原始 IQ 分支。
只有完整图像通过解码后，才保存同编号的 BMP、JSON 和 IQ 文件。
原接收流图及其图像输出目录不受影响。

## 运行与参数

```bash
/home/zhangkun/miniforge3/envs/gnuradio310/bin/gnuradio-companion pm_rx_analog_v2_iq_gui.grc
# 或运行已生成的程序
/home/zhangkun/miniforge3/envs/gnuradio310/bin/python pm_rx_analog_v2_iq_gui.py
```

默认参数与复制时的 v2 图形接收机一致：USRP RX2 为 405 MHz、5 MSPS，
TX 单载波为 400 MHz，`if_freq=250e3`，`pixel_rate=500e3`。
运行前在 GRC 中设置与发送端相同的 `pixel_rate`（100e3、200e3、
300e3、400e3 或 500e3）；切换速率后停机重启。
`rx_center_hz` 同时控制 UHD 接收中心频率和 JSON 中的频率记录。

输出默认位于 `receivedImage/V2_IQ/`，例如：

```text
received_analog_v2_0000.bmp    320×240 灰度图像
received_analog_v2_0000.json   解码统计和 IQ 窗口元数据
received_analog_v2_0000.fc32   USRP 输出的原始 5 MSPS IQ
```

`.fc32` 是小端交错复数 float32，即每个样本依次为实部和虚部，
每样本 8 字节；它取自 RX 频移和低通之前。可用
`np.fromfile(path, dtype='<c8')` 读取。接收端只保存解码成功帧的 IQ，
不连续记录空闲段或被拒绝的候选帧。再次启动会从输出目录已有的最大
编号之后继续，避免覆盖旧数据。

每个完整 IQ 窗口覆盖从检测到的帧头起一个 100000 字节时隙，
并在两端各加默认 2 ms 的边界余量。帧头位置由相位流样本号按采样率
换算到原始 IQ；滤波器和重采样器会引入固定延迟，因此 JSON 记录的
`estimated_header_offset_in_file` 是估计值，边界余量用于保留实际帧头。
若第一帧紧接程序启动，前端余量会在 IQ 流的第 0 个样本处截断。
JSON 同时记录 IQ 流的绝对样本区间、采样率、RF 中心频率和
`window_complete`。若在最后一帧的零填充期间停机，仍保存已经解出的
图像及当前可用 IQ，并将 `window_complete` 记为 `false`。

完整窗口约为 40.16 MB/帧（100 kSPS）或 8.16 MB/帧（500 kSPS）；
长期接收前应为 IQ 文件预留相应磁盘空间。

## 验证

使用 GNU Radio 3.10.4.0 编译新 GRC，并分别以 500 kSPS 两帧、
100 kSPS 一帧合成 v2 数据通过 GNU Radio 向新汇块输入。各帧均成功
解码，BMP、JSON 和 `.fc32` 编号一致；逐样本比较确认保存的 IQ
与输入 IQ 指定区间相同。
另验证了在最后一帧零填充未收齐时停机，JSON 正确标记短窗口。
尚未连接 USRP 对新流图做现场验证。
