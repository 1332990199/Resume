"""
阶段 3 验收脚本：需求解析 + 完整性检查
=====================================
运行：
    .venv/Scripts/python.exe scripts/run_stage3.py                 # 跑 4 个内置示例
    .venv/Scripts/python.exe scripts/run_stage3.py "你的旅行需求"    # 只跑你输入的句子

这里不启动完整的 LangGraph，只是按顺序手动调用两个节点，
并模拟 LangGraph 的「补丁合并」行为（execution_log 拼接，其余字段覆盖）。
这样做的好处：不用等整张图搭好，就能单独调这一个环节。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.nodes.analyzer import analyzer_node  # noqa: E402
from src.nodes.checker import checker_node  # noqa: E402
from src.state import TravelState, initial_state  # noqa: E402

PASS = "[OK]  "
FAIL = "[FAIL]"

CASES = [
    "帮我规划一次成都三日游，预算 2000 元，两个人，喜欢美食和自然风景。",
    "从西安出发，想去杭州玩四天，三个人，预算 6000，喜欢自然风景和摄影，行程别太赶。",
    "帮我规划一次五日游，预算 5000，三个人，喜欢历史。",          # 缺目的地
    "帮我安排个旅行",                                            # 严重缺信息
]


def merge(state: TravelState, patch: dict) -> TravelState:
    """模拟 LangGraph 的节点返回值合并：execution_log 拼接，其他字段覆盖。"""
    new_state: TravelState = dict(state)  # type: ignore[assignment]
    for key, value in patch.items():
        if key == "execution_log":
            new_state[key] = list(new_state.get(key, [])) + list(value)
        else:
            new_state[key] = value  # type: ignore[literal-required]
    return new_state


def run_case(user_input: str, index: int) -> bool:
    print()
    print("=" * 70)
    print(f"示例 {index}：{user_input}")
    print("=" * 70)

    state = initial_state(user_input)

    # ---- 节点 ①：需求解析 ----
    state = merge(state, analyzer_node(state))

    if state.get("error"):
        print(f"{FAIL} 解析出错：{state['error']}")
        return False

    req = state.get("requirements")
    if req is None:
        print(f"{FAIL} 没有解析出需求")
        return False

    print("\n【解析结果】")
    rows = [
        ("目的地", req.destination or "—"),
        ("天数", req.days if req.days is not None else "—"),
        ("预算", f"{req.budget:g} 元" if req.budget else "—"),
        ("人数", req.travelers if req.travelers is not None else "—"),
        ("兴趣", "、".join(req.interests) if req.interests else "—"),
        ("节奏", req.pace),
        ("出发地", req.origin or "—"),
    ]
    for label, value in rows:
        print(f"  {label:<5} {value}")

    if req.assumptions:
        print("\n【模型的观察】")
        for a in req.assumptions:
            print(f"  · {a}")

    # ---- 节点 ②：完整性检查 ----
    state = merge(state, checker_node(state))

    print("\n【检查结果】")
    if state.get("missing_fields"):
        print(f"  {FAIL} 需要用户补充：{state['missing_fields']}")
        clarify = next(
            (log.detail for log in state["execution_log"] if log.title.startswith("信息不足")), ""
        )
        print(f"  追问话术：{clarify}")
    else:
        req2 = state.get("requirements")
        print(f"  {PASS} 信息完整，可以进入搜索阶段")
        if req2 and req2.assumptions:
            print("  已补充的假设：")
            for a in req2.assumptions:
                print(f"    · {a}")

    # ---- 执行日志（LangGraph 里这里会累积所有节点的记录）----
    print("\n【执行日志】")
    for log in state["execution_log"]:
        print(f"  [{log.level:<7}] {log.step:<22} {log.title}")
        if log.detail:
            print(f"            {log.detail}")

    return True


def main() -> int:
    print("阶段 3 验收：需求解析节点 + 完整性检查节点")

    if len(sys.argv) > 1:
        cases = [" ".join(sys.argv[1:])]
    else:
        cases = CASES

    ok = True
    for i, case in enumerate(cases, start=1):
        if not run_case(case, i):
            ok = False

    print()
    print("=" * 70)
    if ok:
        print(f"{PASS} 全部节点调用成功，可以进入阶段 4（搜索与规划节点）")
        return 0
    print(f"{FAIL} 有案例失败")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
