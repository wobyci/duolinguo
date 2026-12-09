"""Write the draft Mandarin script to out/script_zh.json.

The Mandarin lines below are a machine draft (Claude), not yet reviewed by a person.
Simplified characters, spoken live-selling (直播带货) tone. "BrewMate" stays in Latin
letters, every number stays as digits, and prices stay in pounds (39.99英镑, no conversion).
Review and edit out/script_zh.json. This tool will not overwrite it without --force.

Run:  python tools/make_script_zh.py [--force]
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sidecar.languages import MANDARIN  # noqa: E402
from sidecar.script_follower import load_script  # noqa: E402

OUT_PATH = MANDARIN.paths.script

# Line number in samples/script_en.txt -> Mandarin (Simplified).
ZH = {
    1: "哈喽大家好，欢迎回到直播间！今晚真的太谢谢大家来陪我了。",
    2: "新来的朋友记得点个关注，这样我们直播间的福利就一个都不会错过啦。",
    3: "今晚我要给大家看一个特别特别棒的好东西。",
    4: "就是这款BrewMate便携式咖啡磨豆机！",
    5: "它小到可以直接放进包里，但磨起豆子来一点都不输大型磨豆机。",
    6: "来，我给大家近距离看看它长什么样。",
    7: "机身是拉丝铝材质的，拿在手里特别扎实。",
    8: "它只有420克重，跟一瓶矿泉水差不多。",
    9: "顶部这里只有一个简单的按钮。",
    10: "按一下就开始磨，再按一下就停。",
    11: "里面用的是不锈钢锥形刀盘。",
    12: "锥形刀盘磨出来的粉，比便宜的刀片式磨豆机均匀多了。",
    13: "粉磨得越均匀，咖啡喝起来就越顺滑、越香甜。",
    14: "研磨粗细一共有12档可以选。",
    15: "把这个圈往左拧就是细研磨，做意式浓缩刚刚好。",
    16: "往右拧就是粗研磨，用法压壶或者做冷萃都特别合适。",
    17: "中间的档位用来做手冲和滴滤咖啡都很棒。",
    18: "我现在就给大家磨一点豆子，让大家听听声音。",
    19: "大家听，是不是特别安静？一大早用都不会吵醒任何人。",
    20: "20克咖啡豆，大概40秒就能磨好。",
    21: "够冲一大马克杯，或者两小杯。",
    22: "电池是可以充电的，用USB-C线就能充。",
    23: "充满一次电，差不多能磨30次。",
    24: "所以如果你每天喝一杯咖啡，一个月只用充一次电。",
    25: "从没电到充满，大概要2个小时。",
    26: "清洁也超级简单。",
    27: "磨粉仓像这样一拧就下来了。",
    28: "还送一把小刷子，把残留的咖啡粉刷出来就行。",
    29: "千万别放在水龙头下面冲哦，用刷子和干布擦一擦就可以了。",
    30: "好多朋友在评论区问，深烘的豆子能不能磨。",
    31: "可以的，浅烘、中烘、深烘都能磨，完全没问题。",
    32: "有朋友问能不能磨香料。",
    33: "我们建议只用来磨咖啡，不然你的咖啡会有一股胡椒味。",
    34: "那我们来说说，这款到底适合哪些人。",
    35: "如果你经常出门旅行，在酒店、去露营的时候用它就太合适了。",
    36: "如果你在办公室上班，在工位上就能喝到新鲜的咖啡。",
    37: "如果你就是喜欢在家喝好咖啡，这绝对是一个非常实惠的升级。",
    38: "现磨的咖啡比提前磨好的咖啡好喝太多了。",
    39: "咖啡豆磨完只要几分钟，香味就开始流失了。",
    40: "所以冲之前现磨现冲，味道真的差别很大。",
    41: "好啦，大家最期待的环节来了，那就是价格！",
    42: "BrewMate的原价是59.99英镑。",
    43: "但是今晚，只在这场直播里，只要39.99英镑！",
    44: "直降20英镑，比原价便宜了整整三分之一！",
    45: "而且前100单还免费送一个旅行收纳袋。",
    46: "收纳袋里面有软垫，磨豆机放在包里也很安全。",
    47: "今晚有三种颜色：黑色、银色和鼠尾草绿。",
    48: "我最喜欢鼠尾草绿，放在厨房台面上特别好看。",
    49: "今晚所有订单都包邮。",
    50: "订单一般3到5个工作日就能送到。",
    51: "每台磨豆机都有2年质保。",
    52: "如果你不喜欢，30天内可以退货，全额退款。",
    53: "想下单的话，点一下屏幕下方的黄色购物袋就可以了。",
    54: "选好颜色，几秒钟就能付款下单。",
    55: "我已经看到订单开始进来了，太谢谢大家了！",
    56: "这个价格库存有限，大家不要犹豫太久哦。",
    57: "我再给大家演示一遍，看看它有多快。",
    58: "放豆子，盖盖子，按按钮，就搞定了！",
    59: "现在我把粉倒进我的冲煮器里，冲一杯咖啡。",
    60: "闻闻这个味道，太香了，就像在咖啡店里一样。",
    61: "这就是为什么我每一天都在用这台磨豆机。",
    62: "我再回答几个评论区的问题。",
    63: "对，刀盘是可以换的，我们店里也有卖备用刀盘。",
    64: "不用，不需要装任何应用，就一个按钮。",
    65: "对，旅行收纳袋只送前100单哦。",
    66: "记住，直播价39.99英镑，直播一结束就没有了。",
    67: "现在就点黄色购物袋，把它带回家吧！",
    68: "谢谢大家的观看，还有这么多暖心的评论，真的太感谢了。",
    69: "关注一下我们的频道，下次直播福利一开始就会通知你。",
    70: "我们下次见，好好享受你的咖啡吧！",
}


def main() -> int:
    if OUT_PATH.exists() and "--force" not in sys.argv[1:]:
        print(f"{OUT_PATH} exists; not overwriting (use --force)")
        return 1
    script = load_script()
    if set(script) != set(ZH):
        print(f"script and translation differ: missing {sorted(set(script) - set(ZH))}, "
              f"extra {sorted(set(ZH) - set(script))}")
        return 1
    entries = [{"line_id": i, "en": en, "zh": ZH[i], "needs_review": True} for i, en in script.items()]
    OUT_PATH.parent.mkdir(exist_ok=True)
    OUT_PATH.write_text(json.dumps(entries, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {OUT_PATH} ({len(entries)} lines)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
