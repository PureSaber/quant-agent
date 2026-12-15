# quant-agent 维护指南

- 先读 [README](README.md) 的离线复盘步骤。Python 3.10–3.12 按 requirements.lock 独立安装，重建依赖时遵循 README 的锁定流程。
- 单次复盘从 `src/quant_agent/cli.py`、`graph.py` 到 `nodes/pipeline.py`；历史检索见 `research_history.py`。清单在运行目录，笔记另有根目录，测试使用临时样本。
- Studio 证据接口见 [助手契约](docs/WORKBENCH_ASSISTANT.md) 和 `src/quant_agent/workbench_assistant.py`。保留引用校验和离线默认行为，测试使用注入响应。不要在日志里打印凭据或待发送的证据全文。
- 复核改动时运行 `python -m pytest -q tests/test_graph_offline.py tests/test_workbench_assistant.py tests/test_cli.py`。改动历史检索或跨项目清单时，另按 [联邦复核说明](docs/RESEARCH_FEDERATION.md) 核对来源与失败记录。
