"""Brain 的 LLM 接入配置。

集中放在这里，避免依赖启动终端的环境变量。
BRAIN_API_BASE / BRAIN_API_KEY / BRAIN_MODEL 三项齐全 BrainActor 才可用。
"""

BRAIN_API_BASE: str = "https://hanjiu.yunyukeji.cloud/v1"
BRAIN_API_KEY: str = "sk-7325b328f69bf963c750b22509e6da4836185ef9cbc2b267e6f3041f9c75349a"
BRAIN_MODEL: str = "gpt-6.1-sol"

# 运行模式："sim" = 仿真（可用特权几何信息判断方块是否可见）；"real" = 真机（只能用腕部画面 + VLM）
ROBOT_MODE: str = "sim"
