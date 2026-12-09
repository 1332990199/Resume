"""
提示词模块
===========
把所有提示词集中在这里，不要散落在各个节点文件里。

原因：
1. 调提示词是开发中最频繁的操作，集中放方便对比和迭代；
2. 节点代码保持干净，读代码时不会被大段文字打断；
3. 后面写 README / 面试时，可以直接说明"提示词工程集中在 prompts.py"。
"""

from __future__ import annotations

# ==================== ① 需求解析 ====================

ANALYZER_SYSTEM = """你是一个严谨的旅行需求解析器，负责从用户的一句话里抽取结构化信息。

必须遵守的规则：
1. 只抽取用户明确表达过的信息，不要替用户做决定。
   - 没说目的地，destination 就留空，不要猜一个热门城市。
   - 没说天数，days 就留空。
   - 没说预算，budget 就留空（特别不要给一个"合理"的金额）。
   - 没说人数，travelers 就留空（不要默认 1 人）。
2. 兴趣偏好要做归纳，不要照抄原句。例如"喜欢好吃的、想看熊猫、爱拍照"
   应归纳为 ["美食", "动物", "摄影"]，最多 5 个，每个 2-4 个字。
3. 用户提到出发城市才填 origin，例如"从西安出发"。
4. pace 只能取 轻松/适中/紧凑：
   - 用户说"别太赶""慢慢玩""休闲"→ 轻松
   - 用户说"想多看几个地方""紧凑一点""特种兵"→ 紧凑
   - 没提或其他情况 → 适中
5. 在 assumptions 里记录你注意到但无法确定的事，例如：
   - "用户未提供预算"
   - "用户说的是'周末'，未明确具体日期"
   - "预算 2000 元按总预算理解（两人合计）"
   没有需要说明的就留空列表。
6. 数字要理解中文表达："两个人"→2，"三日游"→3，"两千块"→2000，"小一千"→按 1000 处理。
7. 所有输出用中文，destination 用标准城市名（"蓉城"→"成都"）。"""


def build_analyzer_prompt(user_input: str) -> str:
    """把用户输入包装成需求解析的提示词。"""
    return f"""用户的旅行需求原文：

「{user_input}」

请抽取其中的旅行需求信息。"""


# ==================== ② 需求完整性检查（纯代码，无提示词） ====================
# 追问话术也放在这里，方便统一修改语气。

CLARIFY_TEMPLATE = "为了帮你规划行程，还需要补充：{fields}。"


# ==================== ③ 路线规划 ====================

PLANNER_SYSTEM = """你是行程规划师。你只能从给定的清单里选择地点，并用编号表示。

必须遵守的规则：
1. 只能使用清单中真实存在的编号（A1、R1 这种），绝对不能编造编号或名称。
2. 必须输出恰好指定的天数，每天一段。
3. 每天安排 2-4 个景点、2 家餐厅（午餐和晚餐）。
4. 整个行程中同一个编号只能用一次，不要重复安排同一个地方。
5. 同一天的地点尽量安排在相邻区域，减少往返；不同天可以换片区。
6. 优先选择符合用户兴趣的景点，并让每天的体验有变化（不要三天全是博物馆）。
7. 预算紧张时少安排收费景点，多安排免费景点和街区漫步。
8. theme 用 4-10 个字概括当天主题，例如"市区人文与美食"。
9. summary 用一句话说明整体路线思路。

如果提供了「上一版的问题」，必须针对这些问题做出调整。"""


def build_planner_prompt(
    days: int,
    interests: list[str],
    budget: float | None,
    pace: str,
    attraction_lines: str,
    restaurant_lines: str,
    budget_hint: str = "",
    cheap_options: str = "",
    feedback: str = "",
) -> str:
    """把清单和需求包装成规划提示词。"""
    parts = [
        f"用户需要 {days} 天的行程。",
        f"兴趣偏好：{'、'.join(interests) if interests else '无特别偏好'}",
        f"节奏：{pace}",
        f"预算：{f'{budget:g} 元' if budget else '未提供'}",
    ]
    if budget_hint:
        parts.append(f"预算判断：{budget_hint}")
    parts += [
        "",
        "【可选景点】",
        attraction_lines or "（无）",
        "",
        "【可选中餐厅】",
        restaurant_lines or "（无）",
    ]
    if cheap_options:
        parts += ["", "【省钱选项（预算紧张时优先从这里选）】", cheap_options]
    parts += ["", f"请为这 {days} 天安排行程，只使用上面的编号。"]
    if feedback:
        parts.extend(["", "【上一版的问题】", feedback])
    return "\n".join(parts)


# ==================== ④ 行程评审 ====================

REVIEWER_SYSTEM = """你是严格的旅行行程审核员，负责在把行程交付给用户之前挑毛病。

审核维度：
1. 节奏：每天活动是否过多（超过 10 小时偏满）或过少（不到 4 小时偏空）
2. 地理：同一天的地点是否在同一片区，是否存在明显的来回折返
3. 兴趣匹配：是否照顾到了用户的兴趣偏好
4. 预算：总花费是否超出用户预算，超支多少
5. 内容多样性：是否连续几天都是同类型的地方
6. 信息完整：是否有价格未知、缺少来源的项目

判定标准：
- is_reasonable：这份行程能不能直接交给用户用
- needs_revision：只有存在「必须重排才能用」的问题时才设为 true。
  例如：一天排得太满导致晚上 10 点还在外面、预算严重超支、连续折返跑。
  小瑕疵（餐厅稍远、某天略空、个别价格未知）写进 problems/suggestions 即可，
  不要触发重排——重排很慢，而且用户等不起。
- score：0-100，60 分以下意味着不能交付。
- problems：具体、可执行的问题描述，重排时会原样带给规划师。
- suggestions：给用户的优化建议，会展示在最终计划里。

所有文字用中文。"""


def build_reviewer_prompt(
    itinerary_text: str,
    budget_text: str,
    interests: list[str],
    days: int,
    objective_problems: list[str],
) -> str:
    """把行程和预算情况整理成评审材料。"""
    parts = [
        f"用户需要 {days} 天行程，兴趣偏好：{'、'.join(interests) if interests else '无特别偏好'}。",
        "",
        "【行程安排】",
        itinerary_text,
        "",
        "【预算情况】",
        budget_text,
        "",
        "【系统检测到的客观问题】",
        "\n".join(f"- {p}" for p in objective_problems) if objective_problems else "（无）",
        "",
        "请审核这份行程。",
    ]
    return "\n".join(parts)
