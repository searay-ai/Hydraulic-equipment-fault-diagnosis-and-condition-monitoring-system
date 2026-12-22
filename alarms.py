"""根据同一个周期内相邻时点的诊断结果生成告警。"""

from train import TARGET_LEVELS


NORMAL_LEVELS = {component: levels[0] for component, levels in TARGET_LEVELS.items()}


def update_alarms(levels, seconds, previous_levels, events):
    """更新本周期状态，返回本次首次正式告警的部件名列表。"""
    # TODO 3：检查连续两次是否预测到相同的异常等级。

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
