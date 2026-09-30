"""Inherited application profile from the original 5G-TSN reproduction.
Not a universal Rel-20 requirement. No legacy radio model is imported.
"""
from dataclasses import dataclass
from enum import Enum

class FlowType(Enum):
    """流类型定义"""
    EMERGENCY_STOP = "emergency_stop"  # 紧急停止: 1ms
    CLOSED_LOOP = "closed_loop"        # 闭环控制: 2ms
    LEVEL_ALARM = "level_alarm"        # 液位报警: 5ms

@dataclass
class FlowConfig:
    """流配置"""
    flow_type: FlowType
    deadline_ms: float
    priority: int

FLOW_CONFIGS = {
    FlowType.EMERGENCY_STOP: FlowConfig(FlowType.EMERGENCY_STOP, 1.0, 3),
    FlowType.CLOSED_LOOP: FlowConfig(FlowType.CLOSED_LOOP, 2.0, 2),
    FlowType.LEVEL_ALARM: FlowConfig(FlowType.LEVEL_ALARM, 5.0, 1),
}
