# -*- coding: utf-8 -*-
"""TT100K-45 中国道路交通标志中文语义与交规提示映射表。"""

from __future__ import annotations

from typing import TypedDict


class SignInfo(TypedDict):
    """单个交通标志类别的元数据定义。"""

    code: str
    cn_name: str
    category: str
    category_cn: str
    color: str
    advice: str


CATEGORY_COLORS = {
    "indicating": "#2563EB",
    "warning": "#D97706",
    "prohibitory": "#DC2626",
}

CATEGORY_NAMES = {
    "indicating": "指示标志",
    "warning": "警告标志",
    "prohibitory": "禁令标志",
}


def _make_sign(code: str, cn_name: str, category: str, advice: str) -> SignInfo:
    return {
        "code": code,
        "cn_name": cn_name,
        "category": category,
        "category_cn": CATEGORY_NAMES[category],
        "color": CATEGORY_COLORS[category],
        "advice": advice,
    }


SIGN_CATALOG: dict[str, SignInfo] = {
    # ------------------------------------------------------------------
    # 指示标志 (Indicating, 8 类, index 0-7)
    # ------------------------------------------------------------------
    "i2": _make_sign("i2", "非机动车行驶", "indicating", "该车道仅允许非机动车通行，机动车请勿驶入或占用。"),
    "i4": _make_sign("i4", "机动车行驶", "indicating", "指示前方道路或车道供机动车专用通行，请按车道规定行驶。"),
    "i5": _make_sign("i5", "靠右侧道路行驶", "indicating", "指示车辆必须靠右侧道路行驶，注意避让左侧来车。"),
    "il100": _make_sign("il100", "最低限速 100 km/h", "indicating", "多见于高快速路快车道，行驶速度不得低于 100 km/h。"),
    "il60": _make_sign("il60", "最低限速 60 km/h", "indicating", "正常路况下行驶速度不得低于 60 km/h，低速车辆请及时变道让行。"),
    "il80": _make_sign("il80", "最低限速 80 km/h", "indicating", "正常路况下行驶速度不得低于 80 km/h，保持与车流一致的安全车速。"),
    "io": _make_sign("io", "其他指示标志", "indicating", "指示特定通行方向或车道规则，请结合路面标线按指示通行。"),
    "ip": _make_sign("ip", "人行横道", "indicating", "前方设有人行横道，请减速观察并礼让正在通过的行人。"),

    # ------------------------------------------------------------------
    # 警告标志 (Warning, 6 类, index 8-13)
    # ------------------------------------------------------------------
    "w13": _make_sign("w13", "十字交叉路口", "warning", "前方有十字交叉路口，请提前减速、注意观察横向来车并让行。"),
    "w32": _make_sign("w32", "施工", "warning", "前方道路施工，请降低车速、注意绕行导流标志与施工人员。"),
    "w55": _make_sign("w55", "注意儿童", "warning", "前方路段可能有儿童横穿或活动，经过学校/社区周边请谨慎慢行。"),
    "w57": _make_sign("w57", "注意行人", "warning", "前方易有行人横穿道路，请提前减速并做好随时制动准备。"),
    "w59": _make_sign("w59", "注意合流", "warning", "前方存在合流车道（多为右侧合流），注意观察侧方汇入车辆。"),
    "wo": _make_sign("wo", "其他警告标志", "warning", "前方存在潜在道路危险或特殊路况，请保持警惕并适当减速。"),

    # ------------------------------------------------------------------
    # 禁令标志 (Prohibitory, 31 类, index 14-44)
    # ------------------------------------------------------------------
    "p10": _make_sign("p10", "禁止机动车驶入", "prohibitory", "前方道路禁止各类机动车驶入，请提前选择其他通行路线。"),
    "p11": _make_sign("p11", "禁止鸣喇叭", "prohibitory", "禁鸣区域内严禁鸣笛，夜间或经过医院/学校/居民区请保持静音。"),
    "p12": _make_sign("p12", "禁止二轮摩托车驶入", "prohibitory", "前方道路禁止二轮摩托车通行，摩托车驾驶员请注意绕行。"),
    "p19": _make_sign("p19", "禁止向右转弯", "prohibitory", "前方路口禁止车辆右转，请按允许方向通行。"),
    "p23": _make_sign("p23", "禁止向左转弯", "prohibitory", "前方路口禁止车辆左转，如需左转请沿允许路线绕行。"),
    "p26": _make_sign("p26", "禁止载货汽车驶入", "prohibitory", "前方道路禁止货运车辆驶入，货车请遵守限行时段与绕行路线。"),
    "p27": _make_sign("p27", "禁止运输危险物品车辆驶入", "prohibitory", "前方路段禁止危险品运输车辆通行，请立即按专用线路绕行。"),
    "p3": _make_sign("p3", "禁止大型客车驶入", "prohibitory", "前方道路禁止大型载客汽车驶入，大型客车请按指示绕行。"),
    "p5": _make_sign("p5", "禁止掉头", "prohibitory", "前方路口或路段严禁车辆掉头，违规掉头易引发拥堵与事故。"),
    "p6": _make_sign("p6", "禁止非机动车进入", "prohibitory", "前方道路禁止非机动车通行，骑行人员请走专用通道或辅路。"),
    "pg": _make_sign("pg", "减速让行", "prohibitory", "必须减速并观察主路或优先方向来车，确保安全后再行通过。"),
    "ph4": _make_sign("ph4", "限制高度 4 m", "prohibitory", "前方通道净空限高 4 米，超高车辆严禁强行通过。"),
    "ph4.5": _make_sign("ph4.5", "限制高度 4.5 m", "prohibitory", "前方通道净空限高 4.5 米，超高车辆请注意绕行。"),
    "ph5": _make_sign("ph5", "限制高度 5 m", "prohibitory", "前方通道净空限高 5 米，大型货运或特种车辆请核对车高。"),
    "pl100": _make_sign("pl100", "限制速度 100 km/h", "prohibitory", "最高车速不得超过 100 km/h，长距离行驶注意保持车距。"),
    "pl120": _make_sign("pl120", "限制速度 120 km/h", "prohibitory", "最高车速不得超过 120 km/h，切勿超速或疲劳驾驶。"),
    "pl20": _make_sign("pl20", "限制速度 20 km/h", "prohibitory", "最高车速不得超过 20 km/h，请注意控制车速谨慎驾驶。"),
    "pl30": _make_sign("pl30", "限制速度 30 km/h", "prohibitory", "最高车速不得超过 30 km/h，注意控制油门并观察周边行人。"),
    "pl40": _make_sign("pl40", "限制速度 40 km/h", "prohibitory", "最高车速不得超过 40 km/h，保持平稳车速与安全车距。"),
    "pl5": _make_sign("pl5", "限制速度 5 km/h", "prohibitory", "最高车速不得超过 5 km/h，多用于内部区域、窄道或出入口。"),
    "pl50": _make_sign("pl50", "限制速度 50 km/h", "prohibitory", "最高车速不得超过 50 km/h，城市道路注意路口与非机动车。"),
    "pl60": _make_sign("pl60", "限制速度 60 km/h", "prohibitory", "最高车速不得超过 60 km/h，请勿超速行驶。"),
    "pl70": _make_sign("pl70", "限制速度 70 km/h", "prohibitory", "最高车速不得超过 70 km/h，保持安全车距谨慎变道。"),
    "pl80": _make_sign("pl80", "限制速度 80 km/h", "prohibitory", "最高车速不得超过 80 km/h，留意前方路况与出入口车流。"),
    "pm20": _make_sign("pm20", "限制质量 20 t", "prohibitory", "总质量超过 20 吨的车辆禁止通行，请提前绕行。"),
    "pm30": _make_sign("pm30", "限制质量 30 t", "prohibitory", "总质量超过 30 吨的车辆禁止通行，注意桥梁/路段载重限制。"),
    "pm55": _make_sign("pm55", "限制质量 55 t", "prohibitory", "总质量超过 55 吨的车辆禁止通行，重型车辆请核对荷载。"),
    "pn": _make_sign("pn", "禁止车辆停放", "prohibitory", "禁止车辆长时或临时停放（部分路口可即停即走，依标线执行）。"),
    "pne": _make_sign("pne", "禁止驶入", "prohibitory", "前方路段禁止任何车辆驶入（多用于单行道逆向入口），严禁闯行。"),
    "po": _make_sign("po", "其他禁令标志", "prohibitory", "存在特定交通禁止或限制规定，请遵守现场禁令标识。"),
    "pr40": _make_sign("pr40", "解除限制速度 40 km/h", "prohibitory", "40 km/h 限速路段结束，可按道路正常法定限速行驶。"),
}


def get_sign_info(code: str) -> SignInfo:
    """根据 TT100K 类别代码查询中文语义及交规建议，未知类别安全兜底。"""
    if code in SIGN_CATALOG:
        return SIGN_CATALOG[code]
    return {
        "code": code,
        "cn_name": f"未知标志 ({code})",
        "category": "warning",
        "category_cn": "未分类",
        "color": "#64748B",
        "advice": "该类别不在预设 TT100K-45 中文映射表内，请结合现场实际标识判断。",
    }


def list_catalog() -> list[SignInfo]:
    """返回按类别分组顺序排列的 45 类完整目录。"""
    return list(SIGN_CATALOG.values())
