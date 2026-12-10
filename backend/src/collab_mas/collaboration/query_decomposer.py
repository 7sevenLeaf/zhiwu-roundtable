"""v1.22.2 Multi-Agent Compound Query Decomposition, Exclusion Filtering & Belief Revision Engine.

Reproduces 4 core 2024-2025 research frameworks for coordinated MemoryBot, SearchBot,
SupervisorBot, and FollowUpBot handling of complex non-single-type queries:
  - MA-RAG (arXiv:2505.20096, 2025): Planner / Step-Definer atomic sub-task decomposition
  - Query Decomposition with Exclusion & Negation (arXiv:2510.18633, 2025): Separating
    positive sub-queries from explicit negation/exclusion constraints enforced downstream
  - ReAgent (EMNLP 2025) + Belief Revision (EMNLP 2024) + Mem0/A-MEM (2025): Clause-level
    non-monotonic belief revision & 5-role entity attribution (target / negated / background /
    third-party / backup) with span-masked longest-match NER (zero substring collisions)
  - Stage-Aware Multi-Condition Decomposition (ACL 2025): Unified structured plan passed
    across MemoryBot -> SearchBot -> SupervisorBot -> FollowUpBot
"""
from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

EntityRole = Literal["target", "negated", "background", "third_party", "backup"]

# ---------------------------------------------------------------------------
# Boundary-Safe University / College / Alias Lexicon & Patterns
# ---------------------------------------------------------------------------

# Full university names that do not end with "大学/学院" or have special structures
SPECIAL_FULL_UNIVERSITIES: tuple[str, ...] = (
    "中国科学技术大学",
    "中国科学院大学",
    "北京航空航天大学",
    "北京理工大学",
    "北京邮电大学",
    "北京师范大学",
    "哈尔滨工业大学",
    "哈尔滨工程大学",
    "华中科技大学",
    "华中师范大学",
    "华中农业大学",
    "华南理工大学",
    "华南师范大学",
    "华南农业大学",
    "华东师范大学",
    "华东理工大学",
    "华东政法大学",
    "华北电力大学",
    "电子科技大学",
    "西安电子科技大学",
    "杭州电子科技大学",
    "桂林电子科技大学",
    "西安交通大学",
    "上海交通大学",
    "西南交通大学",
    "北京交通大学",
    "重庆交通大学",
    "大连交通大学",
    "西北工业大学",
    "南京航空航天大学",
    "沈阳航空航天大学",
    "南京理工大学",
    "国防科技大学",
    "南方科技大学",
    "上海科技大学",
    "香港中文大学(深圳)",
    "香港中文大学深圳",
    "东北大学",
    "东南大学",
    "西北大学",
    "西南大学",
    "中南大学",
    "中北大学",
    "南京大学",
    "北京大学",
    "清华大学",
    "复旦大学",
    "浙江大学",
    "武汉大学",
    "中山大学",
    "四川大学",
    "山东大学",
    "吉林大学",
    "厦门大学",
    "同济大学",
    "南开大学",
    "天津大学",
    "大连理工大学",
    "重庆大学",
    "湖南大学",
    "湖南师范大学",
    "兰州大学",
    "兰州理工大学",
    "中国农业大学",
    "中国海洋大学",
    "中央民族大学",
    "中国人民大学",
    "中国政法大学",
    "中国传媒大学",
    "中国石油大学",
    "中国矿业大学",
    "中国地质大学",
    "中国药科大学",
    "对外经济贸易大学",
    "中央财经大学",
    "上海财经大学",
    "西南财经大学",
    "中南财经政法大学",
    "东北财经大学",
    "浙江财经大学",
    "江西财经大学",
    "山西财经大学",
    "西南政法大学",
    "西北政法大学",
    "北京科技大学",
    "北京化工大学",
    "北京工业大学",
    "北京林业大学",
    "北京中医药大学",
    "北京外国语大学",
    "北京语言大学",
    "外交学院",
    "上海外国语大学",
    "广东外语外贸大学",
    "上海大学",
    "东华大学",
    "上海理工大学",
    "上海海事大学",
    "苏州大学",
    "南京师范大学",
    "南京邮电大学",
    "南京信息工程大学",
    "南京工业大学",
    "南京农业大学",
    "南京审计大学",
    "河海大学",
    "江南大学",
    "合肥工业大学",
    "安徽大学",
    "安徽工业大学",
    "福州大学",
    "福建师范大学",
    "华侨大学",
    "集美大学",
    "南昌大学",
    "郑州大学",
    "河南大学",
    "河南理工大学",
    "河南师范大学",
    "河北工业大学",
    "河北大学",
    "河北师范大学",
    "湖北大学",
    "湖北工业大学",
    "武汉理工大学",
    "武汉科技大学",
    "暨南大学",
    "深圳大学",
    "广东工业大学",
    "广州大学",
    "汕头大学",
    "东莞理工学院",
    "广西大学",
    "桂林理工大学",
    "云南大学",
    "云南师范大学",
    "贵州大学",
    "海南大学",
    "山西大学",
    "太原理工大学",
    "内蒙古大学",
    "辽宁大学",
    "大连海事大学",
    "沈阳工业大学",
    "沈阳药科大学",
    "东北师范大学",
    "东北林业大学",
    "东北农业大学",
    "延边大学",
    "长春理工大学",
    "哈尔滨理工大学",
    "陕西师范大学",
    "长安大学",
    "西安理工大学",
    "西安建筑科技大学",
    "西安邮电大学",
    "西北农林科技大学",
    "青海大学",
    "宁夏大学",
    "新疆大学",
    "石河子大学",
    "西藏大学",
    "西湖大学",
    "浙江工业大学",
    "浙江理工大学",
    "浙江工商大学",
    "杭州师范大学",
    "宁波大学",
    "温州大学",
    "重庆邮电大学",
    "成都理工大学",
    "四川农业大学",
    "西南石油大学",
    "昆明理工大学",
    "湘潭大学",
    "长沙理工大学",
    "长沙学院",
    "燕山大学",
    "青岛大学",
    "青岛科技大学",
    "山东科技大学",
    "山东师范大学",
    "天津工业大学",
    "天津理工大学",
    "扬州大学",
    "江苏大学",
    "江苏师范大学",
    "常州大学",
    "中国医科大学",
    "首都医科大学",
    "南方医科大学",
    "南京医科大学",
    "天津医科大学",
    "哈尔滨医科大学",
    "山西医科大学",
    "温州医科大学",
    "重庆医科大学",
    "陆军军医大学",
    "海军军医大学",
    "空军军医大学",
    "北京协和医学院",
)

# Short aliases -> canonical full name (ONLY matched on unmasked spans outside full names!)
SHORT_UNIVERSITY_ALIASES: dict[str, str] = {
    "清华": "清华大学",
    "北大": "北京大学",
    "复旦": "复旦大学",
    "上交": "上海交通大学",
    "浙大": "浙江大学",
    "南大": "南京大学",
    "中科大": "中国科学技术大学",
    "国科大": "中国科学院大学",
    "哈工大": "哈尔滨工业大学",
    "哈工程": "哈尔滨工程大学",
    "北航": "北京航空航天大学",
    "北理": "北京理工大学",
    "北邮": "北京邮电大学",
    "北师大": "北京师范大学",
    "北科大": "北京科技大学",
    "西电": "西安电子科技大学",
    "成电": "电子科技大学",
    "电子科大": "电子科技大学",
    "华科": "华中科技大学",
    "华师大": "华东师范大学",
    "华中师大": "华中师范大学",
    "华南理工": "华南理工大学",
    "华理": "华东理工大学",
    "武大": "武汉大学",
    "川大": "四川大学",
    "山大": "山东大学",
    "厦大": "厦门大学",
    "中大": "中山大学",
    "吉大": "吉林大学",
    "同济": "同济大学",
    "南开": "南开大学",
    "天大": "天津大学",
    "大工": "大连理工大学",
    "西交": "西安交通大学",
    "西工大": "西北工业大学",
    "南航": "南京航空航天大学",
    "南理工": "南京理工大学",
    "东南": "东南大学",
    "东大": "东北大学",
    "中南": "中南大学",
    "湖大": "湖南大学",
    "重大": "重庆大学",
    "兰大": "兰州大学",
    "人大": "中国人民大学",
    "上财": "上海财经大学",
    "央财": "中央财经大学",
    "西财": "西南财经大学",
    "贸大": "对外经济贸易大学",
    "中传": "中国传媒大学",
    "苏大": "苏州大学",
    "合工大": "合肥工业大学",
    "杭电": "杭州电子科技大学",
    "重邮": "重庆邮电大学",
    "南邮": "南京邮电大学",
    "武理": "武汉理工大学",
    "国防科大": "国防科技大学",
    "南科大": "南方科技大学",
    "上科大": "上海科技大学",
    "中科院": "中国科学院",
}

# Precompiled special full-name regex (longest first)
_SPECIAL_FULL_UNI_RE = re.compile(
    "|".join(re.escape(u) for u in sorted(SPECIAL_FULL_UNIVERSITIES, key=len, reverse=True))
)

# Generic university/institute pattern (excludes generic academic departments/colleges)
_GENERIC_UNI_RE = re.compile(
    r"([\u4e00-\u9fff]{2,10}(?:大学|学院|研究院|研究所))"
)

# Short alias pattern (longest first; matched ONLY on masked text where full university names were already replaced)
_SHORT_ALIAS_RE = re.compile(
    "|".join(re.escape(k) for k in sorted(SHORT_UNIVERSITY_ALIASES.keys(), key=len, reverse=True))
)

# Non-university college/department nouns (extracted separately as target_colleges, NEVER as schools!)
COLLEGE_DEPT_RE = re.compile(
    r"((?:计算机(?:科学与技术|与工程)?|软件(?:工程)?|人工智能|信息(?:科学与工程|工程|与通信工程)?|"
    r"电子(?:信息|工程|科学与技术)?|自动化|控制(?:科学与工程)?|机械(?:工程)?|材料(?:科学与工程)?|"
    r"电气(?:工程)?|数学(?:与统计)?|物理|化学|生命科学|生物医学|医学|临床医学|药学|护理|"
    r"经济(?:与管理)?|经管|金融|商|管理|法|人文|文|外国语|外语|新闻(?:与传播)?|马克思主义|"
    r"教育|心理|建筑|土木|环境|能源|海洋|航空航天|网络安全|网络空间安全|数据科学|集成电路|微电子|光电|未来技术)"
    r"(?:学院|系|学部))"
)

NON_SCHOOL_EXACT: frozenset[str] = frozenset({
    "在读学院", "拟录取学院", "二级学院", "相关学院", "所在学校", "目标院校", "招生单位",
    "培养单位", "其他学校", "研究生院", "本科院校", "原毕业院校", "某学校", "该学院", "该大学",
    "招生学院", "报考学院", "目标学院", "录取学院", "所在学院", "重点大学", "普通大学",
    "名牌大学", "双非大学", "国内大学", "国外大学", "海外大学", "公办大学", "民办大学",
    "一本大学", "二本大学", "顶尖大学", "综合大学", "师范大学", "理工大学", "财经大学",
    "医科大学", "政法大学", "农林大学", "邮电大学", "工业大学", "科技大学", "交通大学",
    "目标大学", "保底大学", "冲刺大学", "院校学院", "研究生学院", "本科学院", "独立学院",
    "双一流大学", "一流大学", "研究型大学", "高水平大学", "本科大学", "应用型大学", "综合性大学", "全日制大学",
    "中外合作大学", "公费师范学院", "继续教育学院", "国际教育学院", "体育学院", "艺术学院",
    "音乐学院", "美术学院", "电影学院", "戏剧学院", "舞蹈学院", "提交学院",
})

NON_SCHOOL_PREFIX_STRIP_RE = re.compile(
    r"^(?:请问|想问一下|问一下|老师(?:您好|好)?|您好|你好|另外|但是|不过|而是|所以|因此|虽然|如果|要是|假如|"
    r"本来|原本|之前|以前|现在|目前|后来|改(?:考|去|申|报|为)?|换(?:成|考|去)?|转(?:考|去|申)?|"
    r"我(?:自己|本人|目前|现在|本来|原本|之前)?|本人|自己|其实|还是|或者|以及|并且|除了|除开|是|"
    r"(?:并?不|没(?:有)?|不再)(?:想|打算|准备|计划|考虑|愿意)?(?:考|去|报|申|选|冲|要)?|"
    r"放弃(?:报考|申请|考|去)?|排(?:除|掉)|划掉|别(?:推|考|去)|"
    r"想(?:考|去|报|申|冲|进|留)?|打算(?:考|去|报|申)?|准备(?:考|去|报|申)?|计划(?:考|去|报|申)?|"
    r"打算|准备|计划|决定|报考|申请|考取|冲刺|保底|兜底|调剂(?:到|去)?|本科(?:在|是|就读于?)?|"
    r"就读于?|毕业于?|来自|留在|考|报|去|在|读|申|进|冲|选|看|从|到|和|与|跟|比|对|向)+"
)

# Clause splitter preserving logical contrast & sequence order
# Do not split negated switch phrases ("不想改考", "不打算换成", "别转考") across clauses!
_CLAUSE_SPLIT_RE = re.compile(
    r"[，,。！？?!；;\n]+|"
    r"(?=(?:但是|不过|而是|然而|可是|但|却|后来|现在改为|除了|否则|不然))|"
    r"(?<!不)(?<!不想)(?<!不再)(?<!打算)(?<!准备)(?<!考虑)(?<!不要)(?<!别)(?<!再)(?=(?:改考|换成|转考))"
)

# Polarity / role markers inside a clause
# Never include bare `不` (would flip "绩点不高想考浙大" / "不知道清华难不难" / "不确定南大和东南" into negation!)
_NEGATION_SCHOOL_RE = re.compile(
    r"(?:不打算|不准备|不考虑|不愿意|不报考|不申请|没打算|不再|不想|不报|不考|不去|不选|不要|"
    r"并不(?:想|打算|准备|计划|考虑|愿意|报考|申请|考|去|报|申|选)|"
    r"别考虑|别推|别(?=[考去报申选换转改]))"
    r"|(?:放弃|退选|划掉|排除|排掉|去掉|踢掉|pass掉|劝退|不想去)"
    r"|(?:除了|除开|刨除|不含|不包括)"
)
_REVERSAL_AFFIRM_RE = re.compile(
    r"(?:还是(?:决定|想|打算|准备|要)|最终(?:还是|决定)|又(?:想|决定)|改回|重新考虑|"
    r"改考|改报|改申|改选|改为|换成|换考|转考|转申|转报|转向|转而)"
    r"(?:考|去|报|申|选|冲)?"
)
_BACKGROUND_MARKER_RE = re.compile(
    r"(?:我是|本人是?|本科(?:在|是|就读于?)?|就读于?|毕业于|母校(?:是|在)?|来自|目前在|现在在|大[一二三四]在|结合我|以我|按我|基于我|针对我)"
)
_BACKGROUND_SUFFIX_RE = re.compile(r"(?:本科|在读|应届|毕业|大[一二三四]|本校学生|学生|土著)")
_THIRD_PARTY_MARKER_RE = re.compile(
    r"(?:(?:我|俺|咱)?(?:室友|舍友|同学|同班|朋友|学长|学姐|师兄|师姐|对象|男友|女友|男朋友|女朋友|表哥|表姐|表弟|堂哥|闺蜜|发小|邻居|同事|前辈)|"
    r"我?(?:爸|妈|父母|家里人|家长|亲戚|导师推荐我|老师让我)|别人)"
)
_BACKUP_MARKER_RE = re.compile(r"(?:保底|兜底|垫底|调剂|稳妥档|备选|退路)")
_SPRINT_MARKER_RE = re.compile(r"(?:冲刺|冲一冲|冲|梦想校|第一志愿)")
_OWN_SELF_OVERRIDE_RE = re.compile(r"(?:但我|不过我|可是我|而我|我自己|我本人|我只想|我更想|我打算|我想去|我想考)")
_COMPARE_MARKER_RE = re.compile(r"(?:对比|比较|权衡|二选一|三选一|哪个(?:好|更适合|更稳|划算)|还是|vs|VS|之间怎么选)")
_CONDITIONAL_MARKER_RE = re.compile(r"(?:如果|要是|假如|万一|倘若|假设|若).{2,30}(?:就|则|那|不然|否则|还能|怎么)")
_KEEP_OWN_SCHOOL_RE = re.compile(r"(?:留本校|考本校|保本校|本校保研|本校考研|本校直博)")
_PAST_INTENT_RE = re.compile(r"(?:原本|本来|原先|之前|以前|最初|早先)(?:打算|想|准备|计划|要)?(?:考|去|报|申|冲)?")
_ANAPHORIC_ABANDON_RE = re.compile(
    r"(?:现在|后来|最终|已经|干脆|决定|所以)?(?:放弃了?|不考了?|不去了?|算了|不报了?|pass了?|划掉了?|劝退了?|不打算考了?|改主意了?)"
)
_EXPLICIT_SWITCH_RE = re.compile(
    r"(?:改为|改考|换成|换考|转考|转申|转报|改申|改去|转向|现在(?:只)?(?:想|打算|准备|决定)(?:考|去|报|申|冲))"
)

# Degree & track extraction (with negation awareness, supporting full school names, departments & short aliases)
_DEGREE_TERMS: tuple[str, ...] = ("学硕", "专硕", "直博", "硕博连读", "非全日制", "全日制", "博士", "硕士")
_NEGATED_DEGREE_RE = re.compile(
    r"(?:不考|不想考|不读|不想读|不选|不考虑|排除|放弃|不要)"
    r"(?:(?:[\u4e00-\u9fff]{2,12}(?:大学|学院|研究院|研究所)的?)|(?:[\u4e00-\u9fff]{2,6}的))?"
    r"(学硕|专硕|直博|硕博连读|非全日制|博士)"
)

# Specific advisor / professor extraction (longer multi-char verbs BEFORE shorter ones!)
_ADVISOR_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?:拜入|投奔|套磁|联系|报考|想跟着|跟着|想跟|想报|申请|了解|找|进|选)"
        r"([\u4e00-\u9fff]{2,4})(?:导师|教授|副教授|老师|博导|硕导|研究员)(?:的?门下|课题组|团队|实验室)?"
    ),
    re.compile(
        r"([\u4e00-\u9fff]{2,4})(?:导师|教授|副教授|博导|硕导|研究员)(?:的?门下|课题组|团队|实验室|研究方向|招生|怎么样|好不好|收人|适合|招不招)"
    ),
    re.compile(
        r"(?:导师|教授|博导|硕导)(?:是|叫|为)([\u4e00-\u9fff]{2,4})"
    ),
    re.compile(
        r"(?:大学|学院|学校|研究院)的?([\u4e00-\u9fff]{2,3})(?:导师|教授|副教授|老师|博导|硕导|研究员)"
    ),
)
_NON_ADVISOR_WORDS: frozenset[str] = frozenset({
    "这个", "那个", "哪位", "哪个", "哪些", "这些", "那些", "什么", "一位", "某位", "每位", "每个",
    "好的", "大牛", "年轻", "青年", "资深", "著名", "知名", "有名", "出名", "心仪", "热门", "抢手",
    "特聘", "客座", "兼职", "首席", "讲席", "双聘", "外聘", "返聘", "退休", "在职", "专职", "全职",
    "顶尖", "顶级", "一流", "权威", "核心", "主力", "普通", "一般", "靠谱", "负责", "严格", "温柔",
    "佛系", "放养", "神仙", "极品", "强势", "带头", "领军", "杰青", "优青", "长江", "院士",
    "很多", "不少", "部分", "其他", "别的", "任何", "不同", "相关", "对应", "某些", "多数", "少数",
    "个别", "大批", "许多", "各种", "各类", "有关", "具体", "相应",
    "学院", "学校", "院校", "专业", "方向", "研究", "目标", "意向", "定位", "路径", "科研",
    "复试", "备考", "申请", "进度", "升学", "规划", "圆桌", "各位", "几位", "前面", "后面",
    "两位", "三位", "所有", "全部", "优秀", "厉害", "严厉", "温和", "国内", "海外", "本校",
    "外校", "校内", "校外", "行业", "企业", "校企", "联合", "合作", "本科", "硕士", "博士",
    "直博", "推免", "保研", "考研", "面试", "套磁", "联系", "适合", "推荐", "建议",
    "招生", "教务", "辅导", "指导", "班主", "院办", "研招", "主考", "阅卷", "出题", "命题",
    "评审", "答辩", "考核", "授课", "任课", "带教", "值班", "主管", "新生",
    "计算机", "人工智能", "软件工程", "请问", "目前", "现在", "我的", "你的", "他的", "她的",
    "系里", "院里", "组里", "课题", "学术", "工程", "期间", "阶段",
    "数学", "物理", "化学", "生物", "英语", "政治", "语文", "历史", "地理", "哲学", "法学",
    "医学", "临床", "口腔", "护理", "药学", "金融", "经济", "会计", "管理", "工商", "新闻",
    "传播", "中文", "外语", "艺术", "音乐", "美术", "体育", "设计", "建筑", "土木", "机械",
    "材料", "电气", "电子", "通信", "控制", "自动", "软件", "网络", "信安", "网安", "数据",
    "统计", "算力", "算法", "硬件", "芯片", "光电", "能源", "环境", "化工", "海洋", "航空",
    "航天", "交通", "水利", "农学", "林学", "心理", "教育", "社会",
})

# Research topic extraction (technical acronyms + Chinese subfields + open clause match)
_RESEARCH_ACRONYM_RE = re.compile(
    r"(?<![A-Za-z0-9])("
    r"multi[\-\s]?rag|graph[\-\s]?rag|agentic[\-\s]?rag|rag|llm|vlm|mllm|nlp|cv|gnn|rlhf|dpo|orpo|"
    r"lora|qlora|moe|ai\s*agent|multi[\-\s]?agent|diffusion|transformer|slam|fpga|asic|vlsi|"
    r"federated\s*learning|embodied\s*ai|autonomous\s*driving|reinforcement\s*learning|"
    r"knowledge\s*graph|graph\s*neural|computer\s*vision|time\s*series|quant|defi"
    r")(?![A-Za-z0-9])",
    re.I,
)
_RESEARCH_CN_RE = re.compile(
    r"(多智能体|大语言模型|大模型|检索增强生成|知识图谱|信息检索|强化学习|联邦学习|具身智能|"
    r"计算机视觉|自然语言处理|多模态|推荐系统|图神经网络|扩散模型|自动驾驶|机器人控制|"
    r"网络安全|系统安全|分布式系统|数据库内核|操作系统|编译器|嵌入式系统|芯片设计|数字IC|"
    r"生物信息学|医疗影像|计算流体|量子计算|量化金融|计量经济|空间计量|公司金融|数字经济|"
    r"临床肿瘤|神经科学|新能源材料|计算材料|社会计算|计算传播|智慧司法)"
)
_RESEARCH_OPEN_RE = re.compile(
    r"(?:目前在做|正在做|在做|主攻|研究方向(?:是|为)?|科研方向(?:是|为)?|论文做的?是?)"
    r"([A-Za-z0-9\-\+/\u4e00-\u9fff]{2,18}?)(?:方向|领域|课题|研究|工作|项目)"
)

_MAJOR_RE = re.compile(
    r"(计算机科学与技术|计算机|软件工程|人工智能|电子信息|控制工程|通信工程|自动化|"
    r"机械工程|临床医学|口腔医学|金融专硕|金融|法硕|法学|应用统计|统计学|数据科学|"
    r"网络安全|网络空间安全|物联网|集成电路|微电子|材料科学与工程|材料工程|材料物理|材料化学|材料学|高分子材料|无机非金属材料|功能材料|新能源材料|复合材料|材料(?:专业|类|学院|系|方向)|电气工程|电气|"
    r"经济学|应用经济学|心理学|新闻传播|会计专硕|会计|建筑学|土木工程|生物医学工程|数学(?!一|二|三|模考|模拟|真题|复习|基础|强化|冲刺|卷|题|分数|成绩|考|高数|线代|概率|提分)|物理学|化学)"
)
_POLICY_RE = re.compile(
    r"(招生简章|专业目录|复试分数线|复试线|国家线|报录比|推免|保研|夏令营|预推免|调剂|"
    r"学费|奖学金|助学金|一志愿|保护一志愿|跨考|考纲|考试科目|科目代码|秋招|就业|直博|硕博连读|录取|套磁)"
)
_TIER_ONLY_TOKENS: frozenset[str] = frozenset({"985", "211", "双一流", "C9", "华五", "双非", "一本", "二本"})


# ---------------------------------------------------------------------------
# Typed Output Contracts
# ---------------------------------------------------------------------------


class AtomicSubTask(BaseModel):
    """MA-RAG typed sub-task produced by the Planner / Query Decomposer."""

    model_config = ConfigDict(extra="forbid")

    task_id: str
    task_type: Literal[
        "memory_revision",
        "advisor_research_lookup",
        "target_admissions_lookup",
        "comparative_tradeoff",
        "conditional_branch",
        "research_fit_eval",
        "policy_verification",
    ]
    description: str
    assigned_bot: Literal["MemoryBot", "SearchBot", "SupervisorBot", "MentorPanel"]
    search_query: str = ""
    target_entities: list[str] = Field(default_factory=list)
    must_exclude: list[str] = Field(default_factory=list)


class CompoundQueryPlan(BaseModel):
    """Unified multi-agent decomposition plan shared by MemoryBot, SearchBot, SupervisorBot & FollowUpBot."""

    model_config = ConfigDict(extra="forbid")

    raw_message: str
    is_compound: bool = False
    logic_archetypes: list[str] = Field(default_factory=list)

    # 5-role entity attribution (strictly separated; zero substring collisions)
    active_target_schools: list[str] = Field(default_factory=list)
    negated_schools: list[str] = Field(default_factory=list)
    turn_negated_schools: list[str] = Field(default_factory=list)
    background_schools: list[str] = Field(default_factory=list)
    other_person_schools: list[str] = Field(default_factory=list)
    backup_schools: list[str] = Field(default_factory=list)
    sprint_schools: list[str] = Field(default_factory=list)

    # Multi-facet non-single-type attributes
    target_colleges: list[str] = Field(default_factory=list)
    majors: list[str] = Field(default_factory=list)
    degree_types: list[str] = Field(default_factory=list)
    negated_degrees: list[str] = Field(default_factory=list)
    target_advisors: list[str] = Field(default_factory=list)
    research_topics: list[str] = Field(default_factory=list)
    policies: list[str] = Field(default_factory=list)
    target_year: int | None = None

    # Coordinated action outputs
    sub_tasks: list[AtomicSubTask] = Field(default_factory=list)
    search_queries: list[str] = Field(default_factory=list)
    focus_keywords: list[str] = Field(default_factory=list)
    supervisor_checklist: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        clean = (item or "").strip()
        if clean and clean not in seen:
            seen.add(clean)
            out.append(clean)
    return out


_SCHOOL_LEFT_BOUNDARY_CUT_RE = re.compile(
    r".*(?:想|要|考|去|报|申|进|读|弃|除|掉|虑|选|看|冲|底|到|在|是|为|有|了|的|"
    r"和(?!浩特)|与|及|跟|或|我|你|他|她|"
    r"只|也|已|都|就|才|却|但|还|又|再|不|没|无|非|别|跨|改|换|转|留|"
    r"上(?!海|饶)|岸|劝|让|叫|给|向|比|对(?!外经贸|外经济)|线|过)"
)


def _clean_generic_school_candidate(raw: str) -> str:
    s = (raw or "").strip()
    s = NON_SCHOOL_PREFIX_STRIP_RE.sub("", s).strip()
    # Split off any preceding clause/verb words glued to an unseen generic school name
    stem = s[:-2] if s.endswith(("大学", "学院")) else (s[:-3] if s.endswith(("研究院", "研究所")) else s)
    suffix = s[len(stem):]
    m_cut = _SCHOOL_LEFT_BOUNDARY_CUT_RE.match(stem)
    if m_cut and not stem.startswith(("成都", "首都", "邯郸")):
        tail = stem[m_cut.end():]
        if len(tail) >= 2:
            s = tail + suffix
    if not s or s in NON_SCHOOL_EXACT or s.endswith(("在读学院", "拟录取学院", "二级学院", "相关学院", "提交学院", "报考学院", "目标学院", "所在学院")):
        return ""
    if any(bad in s for bad in ("成绩单", "证明", "开具", "上传", "材料", "通知")):
        return ""
    if COLLEGE_DEPT_RE.fullmatch(s):
        return ""
    # Reject generic department endings like "计算机学院", "信息工程学院" (NOT full city-prefixed independent colleges like 大连东软信息学院!)
    if s.endswith("学院") and len(s) <= 6 and any(
        k in s for k in ("计算机", "软件", "信息", "电子", "机械", "数学", "经济", "金融", "管理", "人文", "外国语", "新闻", "传播", "法", "医", "护理", "生命", "物理", "化学", "材料", "电气", "自动化", "网络", "数据", "人工智能", "马克思主义", "建筑", "土木", "环境", "工程", "集成电路", "临床", "心理")
    ):
        return ""
    if len(s) < 4:
        return ""
    return s


def extract_boundary_safe_schools(text: str) -> list[tuple[int, int, str, str]]:
    """Boundary-safe longest-match university NER with space-masked passes.

    Guarantees ZERO substring alias collisions:
      - '东北大学' -> [('东北大学')] (NEVER matches '北大'!)
      - '湖南大学'/'西南大学'/'河南大学'/'云南大学' -> NEVER matches '南大'!
      - '西北大学'/'河北大学'/'湖北大学' -> NEVER matches '北大'!
      - '集成电路学院'/'集成电路' -> NEVER matches '成电' ('电子科技大学')!

    Returns sorted list of `(start, end, canonical_name, surface_form)`.
    """
    raw = text or ""
    if not raw:
        return []

    matches: list[tuple[int, int, str, str]] = []
    occupied = [False] * len(raw)

    def _claim(start: int, end: int, canon: str, surface: str) -> None:
        if start < 0 or end > len(raw) or start >= end:
            return
        if any(occupied[start:end]):
            return
        for idx in range(start, end):
            occupied[idx] = True
        matches.append((start, end, canon, surface))

    def _mask_only(start: int, end: int) -> None:
        for idx in range(max(0, start), min(len(raw), end)):
            occupied[idx] = True

    def _masked_view() -> str:
        return "".join(" " if occupied[i] else raw[i] for i in range(len(raw)))

    # Pass 1: Known full official university names (longest first)
    for m in _SPECIAL_FULL_UNI_RE.finditer(raw):
        canon = m.group(0).replace("(", "").replace(")", "")
        _claim(m.start(), m.end(), canon, m.group(0))

    # Mask academic departments/colleges & major terms ("集成电路", "新闻与传播学院", "材料科学与工程学院")
    # so Pass 2 & Pass 3 NEVER extract departments as schools or trigger "成电" inside "集成电路"!
    masked1 = _masked_view()
    for m in COLLEGE_DEPT_RE.finditer(masked1):
        _mask_only(m.start(), m.end())
    for m in re.finditer(r"集成电路|电子信息|东北地区|东南方向|中南部|华南地区|华东地区", masked1):
        _mask_only(m.start(), m.end())

    # Pass 2: Generic `...大学 / ...学院 / ...研究院 / ...研究所` strictly on space-masked remaining text
    masked2 = _masked_view()
    for m in _GENERIC_UNI_RE.finditer(masked2):
        cleaned = _clean_generic_school_candidate(m.group(1))
        if not cleaned:
            continue
        offset = m.group(1).rfind(cleaned)
        s_idx = m.start(1) + max(0, offset)
        e_idx = s_idx + len(cleaned)
        _claim(s_idx, e_idx, cleaned, cleaned)

    # Pass 3: Short university aliases ONLY on unclaimed spans (prevents '东北大学' -> '北大' & '集成电路' -> '成电'!)
    masked3 = _masked_view()
    for m in _SHORT_ALIAS_RE.finditer(masked3):
        s_idx, e_idx = m.start(), m.end()
        if any(occupied[s_idx:e_idx]):
            continue
        alias = m.group(0)
        prev_ch = raw[s_idx - 1] if s_idx > 0 else ""
        next_ch = raw[e_idx] if e_idx < len(raw) else ""
        if alias == "成电" and (prev_ch == "集" or next_ch == "路"):
            continue
        if alias == "上交":
            near_left = raw[max(0, s_idx - 10) : s_idx]
            near_right = raw[e_idx : min(len(raw), e_idx + 6)]
            if re.search(r"材料|作业|论文|表格|申请表|成绩单|文件|资料|时候|何时|统一|按时|先|把|将", near_left) or re.search(
                r"^(?:材料|作业|论文|表格|文件|资料|给|到|了|吗|呢|时间|截止|？|\?)", near_right
            ):
                continue
        if alias == "人大":
            if prev_ch in {"本", "个", "他", "别", "成", "大", "众", "万", "千", "百", "多", "少", "全", "华", "国", "惊", "迷", "动", "感", "吓", "诱", "害", "损", "伤"}:
                continue
            if next_ch in {"一", "二", "三", "四", "五", "多", "数", "批", "群", "家", "口", "脑", "腿", "手", "心", "眼", "命", "事", "物"}:
                continue
        if alias == "重大":
            near_left = raw[max(0, s_idx - 4) : s_idx]
            if prev_ch in {"响", "有", "很", "更", "太", "极", "最", "较", "挺", "蛮"} or re.search(r"影响|意义|作用$", near_left):
                continue
            if next_ch in {"变", "决", "影", "失", "调", "改", "意", "问", "突", "发", "事", "项", "利", "弊", "风", "险", "压", "挑", "难", "危", "机", "转", "折", "贡", "成", "差", "区"}:
                continue
        if alias == "大工":
            if prev_ch in {"三", "四", "五", "各", "重", "庞", "巨"} or next_ch in {"作", "程", "厂", "科", "具", "地", "艺", "序", "人", "匠", "资"}:
                continue
        if alias in {"北大", "南大", "中大", "山大", "川大", "厦大", "吉大", "武大", "天大", "东大", "湖大", "重大", "兰大", "人大", "苏大", "大工"}:
            if next_ch in {"学", "院", "区", "省", "市", "洋", "洲", "路", "街", "门", "楼", "厅", "家", "人", "力", "量", "会", "赛", "约", "概", "多", "部", "半", "幅", "度", "型", "批", "片"}:
                continue
            if prev_ch in {"东", "西", "南", "北", "中", "河", "湖", "山", "云", "海", "江", "浙", "广", "福", "安", "甘", "青", "宁", "辽", "吉", "黑", "贵", "四", "陕", "内"} and alias in {"北大", "南大", "东大", "中大", "山大", "海大"}:
                continue
        if alias == "东南" and next_ch in {"亚", "风", "方", "部", "角", "边", "侧", "面", "省"}:
            continue
        if alias == "中南" and next_ch in {"部", "亚", "海", "财", "民", "林", "政"}:
            continue
        if alias == "东南" and prev_ch in {"向", "往", "在"}:
            continue
        canon = SHORT_UNIVERSITY_ALIASES[alias]
        _claim(s_idx, e_idx, canon, alias)

    matches.sort(key=lambda x: x[0])
    return matches


def extract_clean_school_names(text: str) -> list[str]:
    """Convenience helper returning deduplicated canonical university names with zero substring bugs."""
    return _dedupe([canon for _, _, canon, _ in extract_boundary_safe_schools(text)])


def extract_advisors(text: str) -> list[str]:
    """Extract specific advisor/professor names cleanly while filtering generic role phrases."""
    raw = text or ""
    if not raw:
        return []
    # Mask canonical university spans with spaces for generic patterns so Pattern 2 never swallows
    # trailing chars like '学'/'院' from '东北大学张一川导师' -> '学张一川'.
    school_spans = extract_boundary_safe_schools(raw)
    masked_chars = list(raw)
    for s_idx, e_idx, _, _ in school_spans:
        for i in range(s_idx, e_idx):
            masked_chars[i] = " "
    masked_raw = "".join(masked_chars)

    found: list[str] = []
    # Run school/college-prefixed pattern (index 3) on `raw`, and generic patterns on `masked_raw`
    pattern_inputs = [
        (_ADVISOR_PATTERNS[3], raw),
        (_ADVISOR_PATTERNS[0], masked_raw),
        (_ADVISOR_PATTERNS[1], masked_raw),
        (_ADVISOR_PATTERNS[2], masked_raw),
    ]
    for pat, source_text in pattern_inputs:
        for m in pat.finditer(source_text):
            name = (m.group(1) or "").strip()
            # Strip stray particles/verbs accidentally attached at left edge
            name = re.sub(r"^(?:着|的|和|与|给|向|找|跟|报|进|去|到|入|拜|想|要|是|叫|为)", "", name)
            if not (2 <= len(name) <= 4):
                continue
            if name in _NON_ADVISOR_WORDS or re.match(
                r"^(?:提前|主动|怎么|如何|已经|正在|即将|想要|打算|准备|做|搞|带|招|收|发|写|找|选|跟|联系)", name
            ) or any(
                bad in name
                for bad in (
                    "学院", "大学", "学校", "专业", "方向", "导师", "教授", "老师", "研究",
                    "学硕", "专硕", "硕士", "博士", "考研", "保研", "推免", "招生", "教务",
                    "哪", "什么", "怎么", "如何", "是否", "可以", "能不", "有没", "模型", "算法", "联系",
                )
            ):
                continue
            if name not in found:
                found.append(name)
    return found


def extract_research_topics(text: str) -> list[str]:
    """Extract English/mixed & Chinese research directions (e.g., multi-rag, LLM, 知识图谱, 联邦学习)."""
    raw = text or ""
    found: list[str] = []
    for m in _RESEARCH_ACRONYM_RE.finditer(raw):
        tok = re.sub(r"\s+", " ", m.group(1).strip())
        if tok.lower() not in {x.lower() for x in found}:
            found.append(tok)
    for m in _RESEARCH_CN_RE.finditer(raw):
        tok = m.group(1).strip()
        if tok not in found:
            found.append(tok)
    for m in _RESEARCH_OPEN_RE.finditer(raw):
        tok = m.group(1).strip("的 、，,")
        if 2 <= len(tok) <= 22:
            if any(tok.lower() == x.lower() or x.lower() in tok.lower() for x in found):
                continue
            if not any(b in tok for b in ("考研", "保研", "大学", "学院", "导师")):
                found.append(tok)
    return found[:4]


def _classify_clause_school_roles(
    clause: str,
    clause_schools: list[tuple[int, int, str, str]],
) -> list[tuple[str, EntityRole, bool]]:
    """Attribute each school in a clause to its semantic role (target/negated/background/third_party/backup).

    Returns list of `(canonical_school, role, is_sprint)`.
    """
    results: list[tuple[str, EntityRole, bool]] = []
    has_reversal_affirm = bool(_REVERSAL_AFFIRM_RE.search(clause))
    has_own_override = bool(_OWN_SELF_OVERRIDE_RE.search(clause))
    has_keep_own = bool(_KEEP_OWN_SCHOOL_RE.search(clause))
    prev_role: EntityRole | None = None
    prev_end = -1
    school_result_idx: list[int | None] = []

    for idx, (start, end, canon, _surface) in enumerate(clause_schools):
        left_bound = max(prev_end, start - 16) if prev_end >= 0 else max(0, start - 16)
        left = clause[left_bound:start]
        between_prev = clause[prev_end:start] if prev_end >= 0 else ""
        right = clause[end : min(len(clause), end + 12)]
        near_ctx = f"{left} {right}"

        # 0) Coordinated list inheritance ("不想考A和B", "放弃A、B", "我室友报了A和B")
        if prev_role in {"negated", "third_party", "background", "backup"} and re.fullmatch(
            r"[\s、和与及跟或还有以及]+", between_prev
        ):
            school_result_idx.append(len(results))
            results.append((canon, prev_role, False))
            prev_end = end
            continue

        # 0b) Negated self-background disclaimer ("我不是清华本科，我想考清华") -> NOT a target exclusion!
        if re.search(r"不是$", left.strip()) and _BACKGROUND_SUFFIX_RE.search(right):
            school_result_idx.append(None)
            prev_end = end
            continue

        # 1) Explicit reversal / double negation back to positive ("本来不想考南大，还是决定考南大")
        # Guard against negated switch verbs ("不想改考清华大学", "不打算换成浙江大学") and post-reversal negation.
        neg_matches = list(_NEGATION_SCHOOL_RE.finditer(left))
        rev_matches = list(_REVERSAL_AFFIRM_RE.finditer(left))
        right_neg = bool(
            re.search(
                r"^(?:以外|之外|"
                r"(?:我|本人|自己)?(?:都|也|已经|现在|暂时|先|基本|实在)?(?:排掉|排除|划掉|pass掉|放弃|不再考虑|不考虑|不想考|不打算考|不准备考|不考|不去|不报|不申|不选|算了(?=$|[，,。；;！!？?吧啊])))",
                right,
                re.I,
            )
        )
        valid_rev_matches = [
            m for m in rev_matches
            if not any(
                nm.end() <= m.start()
                and re.fullmatch(r"(?:再|去|盲目|轻易|随便)?", left[nm.end() : m.start()])
                for nm in neg_matches
            )
        ]
        last_neg_pos = neg_matches[-1].end() if neg_matches else -1
        last_rev_pos = valid_rev_matches[-1].end() if valid_rev_matches else -1

        if has_reversal_affirm and last_rev_pos > last_neg_pos and not right_neg:
            school_result_idx.append(len(results))
            results.append((canon, "target", bool(_SPRINT_MARKER_RE.search(left))))
            prev_role, prev_end = "target", end
            continue

        # 2) Explicit exclusion / negation ("不想考南京大学", "除了清华之外", "放弃武大", "不想改考清华", "清华我不考了", "A和B都不考虑了")
        if last_neg_pos >= 0 or right_neg:
            school_result_idx.append(len(results))
            results.append((canon, "negated", False))
            if right_neg:
                # Backward-propagate post-positioned negation to immediately preceding coordinated targets ("A和B以外", "A、B都不考虑了")
                j = idx - 1
                while j >= 0:
                    gap = clause[clause_schools[j][1] : clause_schools[j + 1][0]]
                    res_i = school_result_idx[j]
                    if (
                        re.fullmatch(r"[\s、和与及跟或还有以及]+", gap)
                        and res_i is not None
                        and results[res_i][1] == "target"
                    ):
                        results[res_i] = (results[res_i][0], "negated", False)
                        j -= 1
                    else:
                        break
            prev_role, prev_end = "negated", end
            continue

        # 3) Third-party attribution ("我室友考上了清华大学", "我爸让我考复旦")
        if _THIRD_PARTY_MARKER_RE.search(left) and not has_own_override:
            school_result_idx.append(len(results))
            results.append((canon, "third_party", False))
            prev_role, prev_end = "third_party", end
            continue

        # 4) Background / alma mater ("我本科在四川大学", "南京大学大三学生")
        if (_BACKGROUND_MARKER_RE.search(left) or _BACKGROUND_SUFFIX_RE.search(right)) and not re.search(
            r"(?:想去|想考|打算考|准备考|报考|申请|冲刺|保底|改考|换成|转考|拜入|调剂)", left
        ):
            school_result_idx.append(len(results))
            results.append((canon, "background", False))
            if has_keep_own:
                results.append((canon, "target", False))
            prev_role, prev_end = "background", end
            continue

        # 5) Backup / safety / adjustment school ("保底华东师范大学", "调剂到苏州大学")
        if _BACKUP_MARKER_RE.search(left) or _BACKUP_MARKER_RE.search(right):
            school_result_idx.append(len(results))
            results.append((canon, "backup", False))
            prev_role, prev_end = "backup", end
            continue

        # 6) Positive target school (default)
        is_sprint = bool(_SPRINT_MARKER_RE.search(near_ctx))
        school_result_idx.append(len(results))
        results.append((canon, "target", is_sprint))
        prev_role, prev_end = "target", end

    return results


# ---------------------------------------------------------------------------
# Main Decomposition Planner (MA-RAG + Exclusion RAG + Belief Revision)
# ---------------------------------------------------------------------------


def decompose_compound_query(
    message: str,
    *,
    profile_major: str | None = None,
    profile_target_paths: list[str] | None = None,
    prev_active_schools: list[str] | None = None,
    prev_excluded_schools: list[str] | None = None,
) -> CompoundQueryPlan:
    """Decompose a simple or multi-intent compound query into a unified multi-agent execution plan."""
    raw = (message or "").strip()
    if not raw:
        return CompoundQueryPlan(raw_message="")

    # 1) Split into ordered clauses and run boundary-safe school NER + role attribution
    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(raw) if c and c.strip()]
    prev_excluded_set = set(prev_excluded_schools or [])
    active_targets: list[str] = []
    negated_schools: list[str] = list(prev_excluded_schools or [])
    background_schools: list[str] = []
    other_person_schools: list[str] = []
    backup_schools: list[str] = []
    sprint_schools: list[str] = []
    turn_negated: list[str] = []
    turn_reversed_affirm: list[str] = []

    past_intent_candidates: list[str] = []
    self_clauses: list[str] = []

    for clause in clauses:
        is_third_party_only = bool(_THIRD_PARTY_MARKER_RE.search(clause)) and not bool(_OWN_SELF_OVERRIDE_RE.search(clause))
        if not is_third_party_only:
            self_clauses.append(clause)
        c_schools = extract_boundary_safe_schools(clause)
        if not c_schools:
            # Cross-clause anaphoric abandonment ("原本打算考西北大学，现在放弃了")
            if past_intent_candidates and _ANAPHORIC_ABANDON_RE.search(clause):
                for abandoned in past_intent_candidates:
                    if abandoned not in turn_negated:
                        turn_negated.append(abandoned)
                    if abandoned not in negated_schools:
                        negated_schools.append(abandoned)
                    active_targets = [s for s in active_targets if s != abandoned]
                    sprint_schools = [s for s in sprint_schools if s != abandoned]
                    backup_schools = [s for s in backup_schools if s != abandoned]
                past_intent_candidates = []
            # Cross-clause stay-at-alma-mater intent ("我是东北大学大三学生，我想留本校保研")
            if (
                background_schools
                and _KEEP_OWN_SCHOOL_RE.search(clause)
                and not _NEGATION_SCHOOL_RE.search(clause)
            ):
                bg0 = background_schools[0]
                if bg0 not in active_targets and bg0 not in turn_negated:
                    active_targets.append(bg0)
            continue
        is_past_clause = bool(_PAST_INTENT_RE.search(clause)) and not bool(_REVERSAL_AFFIRM_RE.search(clause))
        is_switch_clause = bool(_EXPLICIT_SWITCH_RE.search(clause))
        attributed = _classify_clause_school_roles(clause, c_schools)
        if is_switch_clause and past_intent_candidates:
            # Explicit switch ("原本打算考A，改考B") retires A even without separate "放弃了" clause
            for abandoned in past_intent_candidates:
                if abandoned not in [c for c, _, _ in attributed]:
                    if abandoned not in turn_negated:
                        turn_negated.append(abandoned)
                    if abandoned not in negated_schools:
                        negated_schools.append(abandoned)
                    active_targets = [s for s in active_targets if s != abandoned]
            past_intent_candidates = []
        for canon, role, is_sprint in attributed:
            if role == "negated":
                if canon not in turn_negated:
                    turn_negated.append(canon)
                if canon not in negated_schools:
                    negated_schools.append(canon)
                # Belief revision: later negation supersedes earlier target mention!
                active_targets = [s for s in active_targets if s != canon]
                sprint_schools = [s for s in sprint_schools if s != canon]
                backup_schools = [s for s in backup_schools if s != canon]
                past_intent_candidates = [s for s in past_intent_candidates if s != canon]
            elif role == "background":
                if canon not in background_schools:
                    background_schools.append(canon)
            elif role == "third_party":
                if canon not in other_person_schools:
                    other_person_schools.append(canon)
            elif role == "backup":
                if canon not in backup_schools:
                    backup_schools.append(canon)
                if canon not in active_targets and canon not in turn_negated:
                    active_targets.append(canon)
            else:  # target
                if is_past_clause:
                    if canon not in past_intent_candidates:
                        past_intent_candidates.append(canon)
                # Reversal:
                # - Same-turn negation requires explicit reversal cue ("还是决定考A"/"改回A").
                # - Prior-turn exclusion (`prev_excluded_set`) can be directly lifted when the student
                #   affirmatively targets the school in a new turn without negating it in this turn.
                if canon in negated_schools and (
                    _REVERSAL_AFFIRM_RE.search(clause)
                    or (canon in prev_excluded_set and canon not in turn_negated and not is_past_clause)
                ):
                    negated_schools = [s for s in negated_schools if s != canon]
                    turn_negated = [s for s in turn_negated if s != canon]
                    if canon not in turn_reversed_affirm:
                        turn_reversed_affirm.append(canon)
                if canon not in negated_schools and canon not in active_targets:
                    active_targets.append(canon)
                if is_sprint and canon not in sprint_schools and canon not in negated_schools:
                    sprint_schools.append(canon)

    # Carry forward prior session active schools ONLY when current turn didn't name a new target or negate them
    if not active_targets and prev_active_schools:
        for ps in prev_active_schools:
            if ps not in negated_schools and ps not in active_targets:
                active_targets.append(ps)

    # Guarantee strict disjointness: negated schools NEVER appear in active_target_schools
    negated_set = set(negated_schools)
    active_targets = [s for s in _dedupe(active_targets) if s not in negated_set]
    backup_schools = [s for s in _dedupe(backup_schools) if s not in negated_set]
    sprint_schools = [s for s in _dedupe(sprint_schools) if s not in negated_set]
    negated_schools = _dedupe(negated_schools)
    background_schools = _dedupe(background_schools)
    other_person_schools = [s for s in _dedupe(other_person_schools) if s not in set(active_targets)]

    self_text = " ".join(self_clauses) if self_clauses else raw
    # 2) Multi-facet non-single-type extraction (stage/policies anchored on self-clauses to prevent third-party leak!)
    colleges = _dedupe([m.group(1) for m in COLLEGE_DEPT_RE.finditer(self_text)])
    majors = _dedupe(
        _MAJOR_RE.findall(self_text) + ([profile_major] if profile_major else [])
    )
    negated_degree_raw = _dedupe(_NEGATED_DEGREE_RE.findall(self_text))
    positive_degree_text = _NEGATED_DEGREE_RE.sub(" ", self_text)
    degree_types = [
        d for d in _DEGREE_TERMS
        if d in positive_degree_text
    ]
    # Preserve a degree in degree_types if another positive clause explicitly targets it
    # (e.g. "不想考南京大学的学硕，想考东南大学的学硕"), while excluding un-affirmed negated degrees.
    negated_degrees = [d for d in negated_degree_raw if d not in degree_types]
    advisors = extract_advisors(self_text)
    research_topics = extract_research_topics(self_text)
    # Strip negated track spans (e.g. "放弃保研", "不考直博") so abandoned paths never pollute policies or search stage_tok
    positive_track_text = re.sub(
        r"(?:放弃|不打算|不想|不再考虑|无望|没戏|保不了)[^，。！？；;\n]{0,4}(?:保研|推免|夏令营|预推免|考研|统考|直博|读博|出国|留学)"
        r"|(?:保研|推免)(?:放弃|没戏|无望|算了)",
        " ",
        self_text,
    )
    policies = _dedupe(_POLICY_RE.findall(positive_track_text))
    years = [int(y) for y in re.findall(r"(?<!\d)(202[4-9]|203\d)(?!\d)", self_text)]
    target_year = max(years) if years else None

    # 3) Classify logic archetypes
    archetypes: list[str] = []
    if turn_negated and active_targets:
        archetypes.append("negation_switch")
    elif turn_negated:
        archetypes.append("exclusion_filter")
    if turn_reversed_affirm:
        archetypes.append("double_negation_reversal")
    if background_schools and active_targets:
        archetypes.append("background_vs_target")
    if other_person_schools:
        archetypes.append("third_party_isolation")
    if advisors or research_topics:
        archetypes.append("advisor_research_fit")
    if len(active_targets) >= 2 and _COMPARE_MARKER_RE.search(raw):
        archetypes.append("comparative_tradeoff")
    if sprint_schools and backup_schools:
        archetypes.append("sprint_backup_ladder")
    if _CONDITIONAL_MARKER_RE.search(raw):
        archetypes.append("conditional_branch")
    if re.search(r"跨考|跨专业|转专业", raw):
        archetypes.append("cross_major_constraint")
    if (re.search(r"考研|保研|推免|直博", raw) or any(p in {"考研", "保研", "直博"} for p in (profile_target_paths or []))) and re.search(r"秋招|就业|实习|工作|考公|出国|留学", raw):
        archetypes.append("dual_track_conflict")
    if re.search(r"分数线|复试线|报录比|名额|科目代码|\d{3}", raw):
        archetypes.append("policy_numeric_check")
    if not archetypes:
        archetypes.append("standard_single_intent")

    is_compound = (
        len(archetypes) >= 2
        or bool(turn_negated)
        or bool(advisors)
        or bool(research_topics)
        or bool(other_person_schools)
        or (bool(background_schools) and bool(active_targets))
        or len(active_targets) >= 2
    )

    # 4) Build MA-RAG Atomic Sub-Tasks & Facet-Specific Search Queries (ZERO negated schools!)
    sub_tasks: list[AtomicSubTask] = []
    search_queries: list[str] = []
    supervisor_checklist: list[str] = []

    primary_school = active_targets[0] if active_targets else ""
    primary_college = colleges[0] if colleges else ""
    primary_major = majors[0] if majors else ""
    primary_degree = degree_types[0] if degree_types else ""
    profile_paths = list(profile_target_paths or [])
    negated_baoyan_self = bool(
        re.search(
            r"(?:放弃|不打算|不想|不再考虑|无望|没戏|保不了)[^，。！？；;\n]{0,4}(?:保研|推免|夏令营|预推免)|(?:保研|推免)(?:放弃|没戏|无望|算了)|不保研",
            self_text,
        )
    )
    is_baoyan_stage = bool(
        re.search(r"保研|推免|夏令营|预推免", positive_track_text)
        or (
            not negated_baoyan_self
            and not re.search(r"考研|统考|408", positive_track_text)
            and "保研" in profile_paths
            and "考研" not in profile_paths
        )
    )
    stage_tok = (
        "保研 推免" if is_baoyan_stage
        else ("直博 博士" if ("直博" in degree_types or "博士" in degree_types) else "考研 硕士")
    )
    year_tok = str(target_year) if target_year else ""

    if turn_negated:
        sub_tasks.append(
            AtomicSubTask(
                task_id="T_MEM_REVISE",
                task_type="memory_revision",
                description=f"从记忆与候选目标中移除已放弃院校「{'、'.join(turn_negated)}」，切换主目标至「{'、'.join(active_targets) or '待定'}」",
                assigned_bot="MemoryBot",
                target_entities=list(active_targets),
                must_exclude=list(negated_schools),
            )
        )
        supervisor_checklist.append(f"严禁将已放弃院校（{'、'.join(turn_negated)}）作为目标院校检索或回复")

    if advisors:
        adv = advisors[0]
        q_adv = " ".join(
            tok for tok in [primary_school, primary_college or primary_major, adv, "导师 研究方向 论文 招生"] if tok
        ).strip()
        search_queries.append(q_adv)
        sub_tasks.append(
            AtomicSubTask(
                task_id="T_SEARCH_ADVISOR",
                task_type="advisor_research_lookup",
                description=f"核查目标导师「{primary_school}{primary_college}{adv}」的公开研究方向、课题组与招生要求",
                assigned_bot="SearchBot",
                search_query=q_adv,
                target_entities=[e for e in [primary_school, adv] if e],
                must_exclude=list(negated_schools),
            )
        )
        supervisor_checklist.append(f"必须回应目标导师「{adv}」的核查路径与套磁建议，禁止虚构未查到的论文细节")

    if research_topics:
        rt_str = " / ".join(research_topics[:2])
        sub_tasks.append(
            AtomicSubTask(
                task_id="T_EVAL_FIT",
                task_type="research_fit_eval",
                description=f"评估学生当前「{rt_str}」研究经历与「{primary_school or '目标院校'}{primary_college}{advisors[0] if advisors else ''}」的匹配度与补齐策略",
                assigned_bot="MentorPanel",
                target_entities=[e for e in [primary_school, *advisors[:1], *research_topics[:2]] if e],
                must_exclude=list(negated_schools),
            )
        )
        supervisor_checklist.append(f"必须结合学生「{rt_str}」研究背景评估匹配度并给出可验证成果呈现建议")

    if primary_school:
        policy_tail = (
            " ".join(policies[:2])
            if policies
            else ("夏令营 预推免 接收办法" if is_baoyan_stage else "招生简章 复试 考纲")
        )
        q_school = " ".join(
            tok for tok in [primary_school, year_tok, primary_college or primary_major, primary_degree, stage_tok, policy_tail, "最新"] if tok
        ).strip()
        search_queries.append(q_school)
        sub_tasks.append(
            AtomicSubTask(
                task_id="T_SEARCH_TARGET",
                task_type="target_admissions_lookup",
                description=f"检索目标院校「{primary_school}{primary_college}{primary_degree}」当届最新招生目录、考纲与复试要求",
                assigned_bot="SearchBot",
                search_query=q_school,
                target_entities=[primary_school],
                must_exclude=list(negated_schools),
            )
        )
        supervisor_checklist.append(f"所有政策与定位建议必须围绕真实目标院校「{primary_school}」展开")

    if len(active_targets) >= 2 and len(search_queries) < 2:
        sec_school = active_targets[1]
        policy_tail = (
            " ".join(policies[:2])
            if policies
            else ("夏令营 预推免 考核" if is_baoyan_stage else "招生简章 复试分数线")
        )
        q_sec = " ".join(
            tok for tok in [sec_school, year_tok, primary_major, primary_degree, stage_tok, policy_tail, "最新"] if tok
        ).strip()
        search_queries.append(q_sec)
        sub_tasks.append(
            AtomicSubTask(
                task_id="T_COMPARE",
                task_type="comparative_tradeoff",
                description=f"对比「{primary_school}」与「{sec_school}」的门槛、报录风险与适配度",
                assigned_bot="MentorPanel",
                search_query=q_sec,
                target_entities=active_targets[:2],
                must_exclude=list(negated_schools),
            )
        )
    elif primary_school and len(search_queries) < 2 and not advisors:
        extra_tail = "夏令营 推免 接收名额 考核" if is_baoyan_stage else "报录比 复试分数线 考试科目"
        q_extra = " ".join(
            tok for tok in [primary_school, year_tok, primary_college or primary_major, primary_degree or stage_tok, extra_tail] if tok
        ).strip()
        search_queries.append(q_extra)

    if "conditional_branch" in archetypes:
        sub_tasks.append(
            AtomicSubTask(
                task_id="T_CONDITIONAL",
                task_type="conditional_branch",
                description="分情景拆解主线与备选分支的触发条件、时间红线和止损切换动作",
                assigned_bot="SupervisorBot",
                target_entities=list(active_targets),
                must_exclude=list(negated_schools),
            )
        )
        supervisor_checklist.append("必须分别给出条件成立与不成立时的具体应对方案")

    search_queries = _dedupe(search_queries)[:2]
    focus_keywords = _dedupe(
        active_targets[:2]
        + colleges[:1]
        + advisors[:1]
        + research_topics[:2]
        + ([primary_degree] if primary_degree else [])
        + majors[:1]
        + policies[:2]
    )[:6]

    return CompoundQueryPlan(
        raw_message=raw,
        is_compound=is_compound,
        logic_archetypes=archetypes,
        active_target_schools=active_targets,
        negated_schools=negated_schools,
        turn_negated_schools=_dedupe(turn_negated),
        background_schools=background_schools,
        other_person_schools=other_person_schools,
        backup_schools=backup_schools,
        sprint_schools=sprint_schools,
        target_colleges=colleges,
        majors=majors,
        degree_types=degree_types,
        negated_degrees=negated_degrees,
        target_advisors=advisors,
        research_topics=research_topics,
        policies=policies,
        target_year=target_year,
        sub_tasks=sub_tasks,
        search_queries=search_queries,
        focus_keywords=focus_keywords,
        supervisor_checklist=supervisor_checklist,
    )


def doc_violates_exclusion(
    doc_text: str,
    *,
    excluded_schools: list[str],
    active_target_schools: list[str],
    excluded_tier_groups: list[str] | None = None,
) -> tuple[bool, list[str]]:
    """Exclusion-RAG filter: return (True, hit_excluded) if doc primarily covers an excluded school or tier group."""
    excl_groups = [str(g).strip() for g in (excluded_tier_groups or []) if str(g).strip()]
    if not excluded_schools and not excl_groups:
        return False, []
    text = doc_text or ""
    doc_schools = extract_clean_school_names(text)
    excl_set = set(excluded_schools)
    target_set = set(active_target_schools)
    hit_excluded = [s for s in doc_schools if s in excl_set]
    text_lower = text.lower()
    for eg in excl_groups:
        if eg.lower() in text_lower and eg not in hit_excluded:
            hit_excluded.append(eg)
    if not hit_excluded:
        return False, []
    # Keep ONLY if the document also substantively discusses an active target school
    hit_active = [s for s in doc_schools if s in target_set]
    if hit_active:
        return False, []
    return True, hit_excluded
