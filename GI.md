# HandsOn × Generalist Improvement

`third_party/generalist-improvement` 固定在作者版 `b288652`。适配以 HandsOn 官方多任务 π0.5 `120000` 权重为基座，动作空间为 EEF52、推理窗口为 30 控制步。FSFT 用 GI 的成功筛选和 flow-matching 目标微调动作输出层，Q/V critic 复用 GI 的 BroNet、MC/TD 损失、EMA 和 ensemble 最小值评分。模型与仿真分别运行在 OpenPI 和 HandsOn 环境。

~~~bash
git submodule update --init third_party/generalist-improvement
export XLA_PYTHON_CLIENT_PREALLOCATE=false
model_args=(--checkpoint "$CKPT" --normalization "$NORM" --tokenizer "$TOKENIZER")
~~~

`MODEL_PYTHON` 指向 HandsOn OpenPI 的 Python。权重用 `120000` 目录，归一化用它自带的 `norm_stats.json`。以下命令在仓库根目录执行。

## 采集训练回合

基座服务默认 N=1。开启 replay 后，HandsOn 的原生 rollout 在每次模型请求记录三路 RGB、EEF52 状态、prompt、下发的动作块及实际执行步数，结束后写出完整结果。

~~~bash
"$MODEL_PYTHON" -m gi_adapter serve "${model_args[@]}" \
  --port 38427 --record-replay --metadata-output "$RUN/policy.json"
~~~

用 HandsOn 仿真环境执行。G4 需要将 `TMPDIR` 指向当前用户可写的目录，并沿用节点配置的 `LD_LIBRARY_PATH`，以便 IsaacLab 写日志和加载渲染库。使用 `CUDA_VISIBLE_DEVICES` 固定仿真卡时，同时把 `HANDSON_ISAACSIM_RENDERER_GPU` 设为同一张卡的物理编号。为训练和留出各选一组不同的 task/seed，每个回合使用独立输出目录。

~~~bash
PYTHONPATH="$PWD/handson" "$SIM_PYTHON" -m handson.evaluation \
  --task t43_squeeze_scissors --seed "$SEED" --model pi05 \
  --policy-url http://127.0.0.1:38427 --policy-metadata "$RUN/policy.json" \
  --output "$RUN/rollout-$SEED"
~~~

将其中的 `policy_*/gi_replay` 目录传给训练命令。可直接读取 BoNFlywheel 已保存的闭环部署目录（`result.json`、`commands.npy`、`experience/`）。用可重复的 `--branches DIR` 读取已实跑并有终局标签的分支目录。旧记录的 `failure` 若缺少原生失败证据会被跳过。

新录回合使用实际下发和执行的控制步数。诊断提前收尾和人工中断会被跳过。默认每 30 步重规划一次。导入较短周期的 BoNFlywheel 数据时，训练和评分都使用相同的 `--replan-steps`。

## FSFT 训练和部署

成功回合使用实际执行动作。训练窗口在同一回合内取最多 30 步，尾部用最后一帧命令补齐。另可用 `--expert FILE.npz` 提供单个专家窗口，字段为 `state`、`prompt`、`front`、`wrist_left`、`wrist_right` 和 `actions`。输出是可在服务端加载的 π0.5 动作投影层。

~~~bash
"$MODEL_PYTHON" -m gi_adapter policy-train "${model_args[@]}" \
  --steps 500 --batch-size 1 --output "$RUN/head.npz" \
  "$TRAIN_REPLAY_1" "$TRAIN_REPLAY_2"

"$MODEL_PYTHON" -m gi_adapter serve "${model_args[@]}" \
  --head "$RUN/head.npz" --port 38427
~~~

## RM 训练、留出评估和 Best-of-N

`rm-encode` 缓存冻结 π0.5 的 PaliGemma 末层 prefix 均值、归一化状态和动作、后继观测及回报。完整回合用 GI 的每控制步 −1、成功步 0 的回报，在已记录的后继观测上做 TD，自然回合终点停止 bootstrap。若分支仅有候选起点和固定续跑的终局记录，训练使用该续跑的完整折扣回报。

RM 输入是打算执行的候选前缀。成功或终止发生在块中间时，仍保留该请求选择的原始前缀。这样训练和选优使用相同的动作定义。

~~~bash
"$MODEL_PYTHON" -m gi_adapter rm-encode "${model_args[@]}" \
  --output "$RUN/train.npz" "$TRAIN_REPLAY_1" "$TRAIN_REPLAY_2"
"$MODEL_PYTHON" -m gi_adapter rm-train --features "$RUN/train.npz" \
  --steps 2000 --mc-warmup 1000 --batch-size 64 --output "$RUN/rm"

"$MODEL_PYTHON" -m gi_adapter rm-encode "${model_args[@]}" \
  --output "$RUN/val.npz" "$VAL_REPLAY"
"$MODEL_PYTHON" -m gi_adapter rm-eval --features "$RUN/val.npz" --rm "$RUN/rm"
~~~

`rm-eval` 检查训练与留出的 task/seed 互斥并报告回报 RMSE。用 `rm-score` 对同一观测下的既有候选批量评分，输出分数、最佳索引和选中动作。候选数组为 `(N, H, 52)`，`H` 覆盖 RM 的重规划长度。

~~~bash
"$MODEL_PYTHON" -m gi_adapter policy-sample "${model_args[@]}" --head "$RUN/head.npz" \
  --observation "$OBS_NPZ" --candidates 8 --seed 0 --output "$CANDIDATES_NPY"

"$MODEL_PYTHON" -m gi_adapter rm-score "${model_args[@]}" --rm "$RUN/rm" \
  --observation "$OBS_NPZ" --actions "$CANDIDATES_NPY" --output "$RUN/scores.npz"

"$MODEL_PYTHON" -m gi_adapter serve "${model_args[@]}" --head "$RUN/head.npz" \
  --rm "$RUN/rm" --candidates 8 --candidate-batch-size 1 --port 38427 \
  --record-replay --metadata-output "$RUN/bon-policy.json"
~~~

服务输出分数最高的整段动作。用相同留出 task/seed、FSFT 权重和控制预算，分别以 `--candidates 1` 和 `--candidates 8` 跑原生评测来衡量选优收益。BoN 的候选批大小控制单次模型调用的显存。缓存、RM 和策略 head 记录训练时使用的权重、归一化和 tokenizer 路径，同一 G4 checkout 中加载时需要保持一致。

G4 的 HandsOn OpenPI 环境使用 JAX 0.6.2、Flax 0.10.2。适配保留 GI 的 critic 更新，并在该 Flax 版本上对参数数组做 EMA。策略训练将冻结主干的前向与动作投影层的梯度更新分开，训练目标与原生 π0.5 的 flow-matching loss 一致。
