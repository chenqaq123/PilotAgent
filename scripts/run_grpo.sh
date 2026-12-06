#!/usr/bin/env bash
# 论文风格数据可视化 Agentic RL (多轮 GRPO) 启动脚本 (Step 4)
# 使用前请先：
#   1. 在 .env 中填好 VLM_JUDGE_BASE_URL / VLM_JUDGE_API_KEY / VLM_JUDGE_MODEL
#   2. 运行 python3 data/prepare_data.py 生成 train.parquet / val.parquet
#
# 参数说明（与下方命令逐项对应）:
# [1. RL 算法配置]
# - algorithm.adv_estimator: 优势函数估计方式；grpo 通过组内相对奖励归一化，不需要单独训练 Critic 模型
#
# [2. 数据配置]
# - data.train_files: 训练集 Parquet 文件路径
# - data.val_files: 验证集 Parquet 文件路径，用于定期验证效果
# - data.train_batch_size: 每轮 rollout 采样的 prompt 数量（实际生成轨迹数 = train_batch_size * rollout.n）
# - data.max_prompt_length: 第 0 轮输入 prompt（含 system prompt + 数据 JSON）允许的最大 token 长度
# - data.max_response_length: 整条多轮轨迹（多轮 <think>/<tool_call>/<tool_response> + 图像 token）允许的最大总长度
# - data.return_raw_chat: 保留原始 chat 消息结构，多轮工具调用 rollout 必须设为 True
#
# [3. 模型与 Actor / Rollout / Ref 配置]
# - actor_rollout_ref.model.path: 多模态底座模型路径（此处使用 Qwen2.5-VL-3B-Instruct）
# - actor_rollout_ref.actor.optim.lr: Actor 策略更新的学习率（RL 阶段通常为 1e-6 左右）
# - actor_rollout_ref.actor.ppo_mini_batch_size: 每次参数更新的 mini-batch 大小（按 prompt 计数，需 <= train_batch_size）
# - actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu: 单卡前向/反向的 micro-batch 大小，多模态序列长，显存紧张时优先调小它
# - actor_rollout_ref.actor.use_kl_loss: 是否把 KL 散度直接加入 Actor loss（GRPO 常用 True）
# - actor_rollout_ref.actor.kl_loss_coef: KL 损失权重，防止策略偏离参考模型过远
# - actor_rollout_ref.rollout.name: 在线采样推理后端；verl 多轮工具调用推荐 sglang
# - actor_rollout_ref.rollout.mode: 推理服务模式；自定义 AgentLoopBase 需要设为 async
# - actor_rollout_ref.rollout.n: 每个 prompt 采样的轨迹条数（GRPO 需要 n > 1 用于组内对比）
# - actor_rollout_ref.rollout.gpu_memory_utilization: 推理引擎占用的显存比例 (0~1)
# - actor_rollout_ref.rollout.agent.agent_loop_config_path: 自定义 AgentLoopBase 注册配置（指向 ChartAgentLoop）
# - actor_rollout_ref.rollout.agent.default_agent_loop: 默认路由的 AgentLoop 名称（与 configs/agent.yaml 对应）
# - actor_rollout_ref.rollout.multi_turn.enable: 开启多轮 Agentic 交互（自动对 <tool_response> 设 loss_mask=0）
# - actor_rollout_ref.rollout.multi_turn.max_assistant_turns: 模型单条轨迹最多生成的助手轮数（如最多迭代 4 轮）
# - actor_rollout_ref.rollout.multi_turn.max_user_turns: 环境最多返回 <tool_response> 的轮数
# - actor_rollout_ref.rollout.multi_turn.tool_config_path: 工具注册配置文件路径（指向 RenderCodeTool）
# - actor_rollout_ref.rollout.multi_turn.format: 工具调用标签解析格式；Qwen2.5 系列原生使用 hermes (<tool_call>)
# - actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu: 参考模型计算 log_prob 时的单卡 micro-batch 大小
#
# [4. 自定义 Reward 函数]
# - reward.custom_reward_function.path: 自定义打分脚本路径（规则校验 + VLM-as-a-Judge）
# - reward.custom_reward_function.name: 打分函数名 compute_score
#
# [5. Trainer 配置]
# - trainer.project_name: 项目名（用于 wandb 等实验管理归类）
# - trainer.experiment_name: 实验名（同时影响 checkpoint 目录命名）
# - trainer.n_gpus_per_node: 单机使用的 GPU 数量
# - trainer.nnodes: 训练节点数（单机为 1）
# - trainer.total_epochs: 遍历完整训练集的总轮数
# - trainer.logger: 日志后端列表，["console"] 表示仅打印到终端
# - trainer.save_freq: 每隔多少 step 保存一次 checkpoint
# - trainer.test_freq: 每隔多少 step 在验证集上评估一次

# -e: 命令报错即退出; -u: 未定义变量报错; -o pipefail: 管道任一步失败即退出
set -euo pipefail

# 确保 verl 能导入当前项目里的 tools.verl_render_tool
export PYTHONPATH="${PYTHONPATH:-}:$(pwd)"

# 支持通过环境变量覆盖默认模型与数据路径
MODEL_PATH="${MODEL_PATH:-/home/gugugu/my/models/Qwen3-VL-8B-Thinking}"
TRAIN_FILE="${TRAIN_FILE:-data/processed/train.parquet}"
VAL_FILE="${VAL_FILE:-data/processed/val.parquet}"

mkdir -p outputs

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files="${TRAIN_FILE}" \
    data.val_files="${VAL_FILE}" \
    data.train_batch_size=16 \
    data.max_prompt_length=2048 \
    data.max_response_length=8192 \
    data.return_raw_chat=True \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
    actor_rollout_ref.model.use_remove_padding=False \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size=8 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.n=4 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.45 \
    actor_rollout_ref.rollout.agent.agent_loop_config_path=configs/agent.yaml \
    actor_rollout_ref.rollout.agent.default_agent_loop=sci_chart_agent \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=4 \
    actor_rollout_ref.rollout.multi_turn.max_user_turns=4 \
    actor_rollout_ref.rollout.multi_turn.tool_config_path=configs/tool_config.yaml \
    actor_rollout_ref.rollout.multi_turn.format=hermes \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2 \
    reward.custom_reward_function.path="$(pwd)/rewards/custom_reward.py" \
    reward.custom_reward_function.name=compute_score \
    trainer.project_name="verl_sci_chart_agent" \
    trainer.experiment_name="qwen3vl_8b_thinking_origin_grpo" \
    trainer.n_gpus_per_node=2 \
    trainer.nnodes=1 \
    trainer.total_epochs=1 \
    trainer.logger='["console"]' \
    trainer.default_local_dir=outputs/checkpoints \
    trainer.save_freq=25 \
    trainer.test_freq=25 \
    2>&1 | tee outputs/train.log
