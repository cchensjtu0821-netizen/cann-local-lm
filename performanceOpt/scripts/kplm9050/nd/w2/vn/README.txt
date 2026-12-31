麒麟 9050 单请求 NCH-1B 性能样例
随机模型，裁剪词表 84,480。请将压缩包解到手机 /data/local/tmp 下的独立可写目录。
在设备 shell 中进入该目录后执行

sha256sum -c SHA256SUMS
sh run_npu.sh text 192
sh run_npu.sh image 160

文本为固定的 7 个输入 ID。图文从 512 × 512 的 pixels.f32 生成 64 个视觉向量，
再接上相同的文本。图文每次都会重新运行 ViT，在同一进程里并行加载两组模型。
视觉桥接输出直接从内存传给语言模型。图文使用 nd/joint，文本使用 nd/run2。
若要复核分进程对照，可执行 sh run_split.sh image 160，该命令会写入 vit_phone.bin。
ViT 的 51 个投影使用 W8A8。主干使用对称 W2A8，lm_head 使用 W4A8。
Decode 图为 aheaddec，每步一次同步调用，含全部 28 层、全词表打分和贪心选词。
输入和生成共享 256 个位置。text 最多 249 步，image 最多 185 步。
第 0 步来自 Prefill。吞吐为步数乘 1000 除以 wall<N>_ms。
monotonic_begin_ms 减 launch_ms 为本次启动至首词选定的毫秒数，包含程序加载。
程序通过 HIAI_F 运行，已禁止计算图回退。CPU 参与文件、输入、调度和 KV 回写。
本包只验证计算路径和速度，输出 ID 不能用于评价模型能力。
