"""根据同一个周期内相邻时点的诊断结果生成告警。"""

from train import TARGET_LEVELS


NORMAL_LEVELS = {component: levels[0] for component, levels in TARGET_LEVELS.items()}


def update_alarms(levels, seconds, previous_levels, events):
    """更新本周期状态，返回本次首次正式告警的部件名列表。"""
    # TODO 3：检查连续两次是否预测到相同的异常等级。
    #
    # 1. 新建空列表 new_alarms。写 for 循环遍历 levels.items()，
    #    每轮得到 component（部件名）和 level（当前预测等级）。
    #    用 NORMAL_LEVELS[component] 取正常等级，用
    #    previous_levels.get(component) 取上次预测。第一次没有旧值，会得到 None。
    # 2. 如果 component 已经在 events 中，取出 event。若 level 与
    #    event["final_level"] 不同，就在 event["updates"] 里追加
    #    {"seconds": seconds, "level": level}，并更新 event["final_level"]。
    #    此时不再添加新告警。
    # 3. 否则，如果当前等级是异常且等于上次等级，在 events[component]
    #    写入一个字典，字段为 first_seconds、first_level、final_level、updates。
    #    first_seconds 用传入的秒数，两个等级先都填 level，updates 是空列表。
    #    再把 component 追加到 new_alarms。这就是该部件本周期的首次正式告警。
    # 4. 在每轮循环末尾用 previous_levels[component] = level 记住当前等级。
    #    即使本次正常，也要更新，否则会把不相邻的两次异常连起来。
    # 5. 循环结束后返回 new_alarms，删除下面的占位代码。
    #    自测：泵在 10/30/60 秒依次为 1、1、2。只应在 30 秒新发一次告警，
    #    first_level 为 1，final_level 为 2，updates 中有一次 60 秒的等级更新。
    new_alarms = []
    for component, level in levels.items():
        normal_level = NORMAL_LEVELS[component]
        previous_level = previous_levels.get(component)
        if component in events:
            event = events[component]
            if level != event["final_level"]:
                event["updates"].append({"seconds": seconds, "level": level})
                event["final_level"] = level
        elif level != normal_level and level == previous_level:
            events[component] = {
                "first_seconds": seconds,
                "first_level": level,
                "final_level": level,
                "updates": [],
            }
            new_alarms.append(component)
        previous_levels[component] = level
    return new_alarms
