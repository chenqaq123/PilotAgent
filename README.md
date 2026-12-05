# verl-test: 论文风格数据图 Agentic RL Demo

基于 `verl` + `Qwen2.5-VL-3B-Instruct` 的多轮 Agentic RL 学习项目：
给定原始科研数据与绘图需求，模型通过**“写 Python 代码 → 沙箱渲染出图 → 视觉审视排版与美学 → 迭代修改”**的多轮闭环生成论文级数据图，并由 **规则校验 + VLM-as-a-Judge** 给出奖励信号进行 GRPO 训练。

## 目录结构

```text
verl-test/
├── .env                         # VLM-as-a-Judge 接口配置（BASE_URL / API_KEY / MODEL）
├── configs/
│   └── tool_config.yaml         # verl 多轮工具注册配置（挂载 RenderCodeTool）
├── data/
│   └── prepare_data.py          # 生成 4 类论文数据图任务（JSONL + verl Parquet）
├── tools/
│   ├── python_renderer.py       # 隔离沙箱执行 Python 绘图代码并返回 PNG/报错
│   └── verl_render_tool.py      # verl BaseTool 适配层（将渲染图返回到多轮上下文）
├── rewards/
│   └── custom_reward.py         # 三层打分：格式校验 + 执行校验 + VLM-as-a-Judge
└── scripts/
    └── run_grpo.sh              # Qwen2.5-VL-3B-Instruct 多轮 GRPO 启动脚本
```

## 运行步骤

1. **配置 VLM Judge 接口**：编辑 `.env`，填入 `VLM_JUDGE_BASE_URL`、`VLM_JUDGE_API_KEY`、`VLM_JUDGE_MODEL`。
2. **生成数据集**：
   ```bash
   python3 data/prepare_data.py
   ```
3. **本地自测各模块**（无需 GPU）：
   ```bash
   python3 tools/python_renderer.py
   PYTHONPATH=. python3 tools/verl_render_tool.py
   python3 rewards/custom_reward.py
   ```
4. **启动多轮 GRPO 训练**（在已安装 `verl` + `sglang` + `matplotlib` 的 GPU 环境中运行）：
   ```bash
   bash scripts/run_grpo.sh
   ```
