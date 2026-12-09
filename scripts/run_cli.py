"""
阶段 5 验收脚本：完整 LangGraph 工作流
======================================
运行：
    .venv/Scripts/python.exe scripts/run_cli.py
    .venv/Scripts/python.exe scripts/run_cli.py "帮我规划成都三日游，预算 2000，两个人，喜欢美食和自然风景"

这是第一次跑完整的图：
    需求解析 → 需求检查 → 搜索 → 规划 → 预算 → 评审(可能重排) → 输出

用 graph.stream() 而不是 graph.invoke()，这样每一步都能实时看到，
Streamlit 界面用的是同一个方法。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.graph import build_graph, describe_graph  # noqa: E402
from src.state import initial_state  # noqa: E402

PASS = "[OK]  "
FAIL = "[FAIL]"
ICONS = {"info": "·", "warning": "!", "error": "×"}

DEFAULT_INPUT = "帮我规划一次成都三日游，预算 2000 元，两个人，喜欢美食和自然风景。"


def main() -> int:
    user_input = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else DEFAULT_INPUT

    print("LangGraph 智能旅行规划 Agent —— 命令行版")
    print("\n" + describe_graph())
    print(f"\n用户输入：{user_input}\n")
    print("-" * 70)

    start = time.perf_counter()
    graph = build_graph()
    state = initial_state(user_input)

    printed = 0
    final_state = state

    # stream_mode="values"：每次节点执行完，返回一份完整的 State 快照
    for snapshot in graph.stream(state, stream_mode="values"):
        final_state = snapshot
        logs = snapshot.get("execution_log", [])
        for log in logs[printed:]:
            icon = ICONS.get(log.level, "·")
            print(f"{icon} [{log.step}] {log.title}")
            if log.detail:
                print(f"    {log.detail}")
        printed = len(logs)

    elapsed = time.perf_counter() - start
    print("-" * 70)
    print(f"耗时 {elapsed:.1f} 秒\n")

    # ---------- 结果判断 ----------
    if final_state.get("error"):
        print(f"{FAIL} 运行失败：{final_state['error']}")
        return 1

    if final_state.get("missing_fields"):
        print(f"{FAIL} 需求不完整，需要用户补充：{final_state['missing_fields']}")
        question = [log.detail for log in final_state["execution_log"] if log.title.startswith("信息不足")]
        if question:
            print(f"    {question[0]}")
        return 0  # 这是正常的产品行为，不算失败

    plan = final_state.get("final_plan")
    if plan is None:
        print(f"{FAIL} 没有生成最终计划")
        return 1

    print(plan.markdown)

    # ---------- 自检 ----------
    print("\n" + "=" * 70)
    print("运行统计")
    print("=" * 70)
    print(f"  重排次数：{final_state.get('revision_count', 0)}")
    used_search = any(log.step == "travel_search" for log in final_state["execution_log"])
    print(f"  使用搜索工具：{'是' if used_search else '否'}")
    print(f"  来源链接：{len(plan.sources)} 条")
    print(f"  计划文件：outputs/ 目录")

    review = final_state.get("review")
    if review:
        print(f"  评审得分：{review.score}，问题 {len(review.problems)} 条")
        for p in review.problems:
            print(f"    - {p}")

    print(f"\n{PASS} 全流程跑通，可以进入阶段 6（Streamlit 前端）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
