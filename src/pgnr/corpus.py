"""Corpus loading and privacy-oriented text sanitisation.

The open-source package never ships a private corpus.  Users point it at a
directory of Markdown files that they own and are allowed to process.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

from .trust import SEED_SKILL_LABEL, annotate_trust, source_kind_for_path

_SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_\-]{16,}"),
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"(?i)Bearer\s+[A-Za-z0-9._\-]{10,}"),
    re.compile(r"eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{5,}"),  # JWT
    re.compile(r"(?i)(api[_-]?key|access[_-]?token|secret|password)\s*[:=]\s*\S+"),
    re.compile(r"(?:密码|口令|密钥)\s*[:：=]\s*\S+"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S),
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
]

# Secret-looking names are excluded by name at every layer (discovery AND
# ingestion) and never opened.  Any path segment may trigger it, so a
# ``secrets/`` directory protects everything under it.
SENSITIVE_NAME = re.compile(
    r"(\.env|secret|credential|password|passwd|api[_-]?key|token|"
    r"\.pem$|\.key$|id_rsa|id_ed25519|\.p12$|wallet|seed[_-]?phrase)",
    re.I)


def is_sensitive_path(path: str | Path) -> bool:
    """True if any segment of *path* looks secret-bearing."""
    return any(SENSITIVE_NAME.search(part) for part in Path(path).parts)

_SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv", "site-packages"}


@dataclass(frozen=True)
class Document:
    """One Markdown document in a personal knowledge base."""

    doc_id: str          # path relative to the corpus root, POSIX style
    label: str           # first path component, or "root"
    title: str
    headings: tuple[str, ...]
    text: str
    mtime: float = 0.0
    # Trust tier of the source (see trust.TRUST_LEVELS) discounted by the
    # ingestion injection-risk scan; ``risk_flags`` names what tripped it.
    trust: float = 0.8
    source: str = "owner_file"
    risk: float = 0.0
    risk_flags: tuple[str, ...] = ()
    # Alternate names for this document (frontmatter ``aliases:``); a
    # mention of an alias in another document is a fact-edge channel
    # in the pipeline, exactly like a mention of the title.
    aliases: tuple[str, ...] = ()

    @property
    def query_text(self) -> str:
        """Title + early headings: the self-query used for evaluation."""
        return " ".join([self.title, *self.headings[1:5]]).strip()

    @property
    def stem(self) -> str:
        return Path(self.doc_id).stem.lower()


def parse_aliases(text: str) -> tuple[str, ...]:
    """Frontmatter aliases: ``aliases: [甲, 乙]``, ``alias: 甲`` or a
    YAML block list under ``aliases:``.  Only the leading ``---`` block
    is read; an ``aliases:`` line in prose is not frontmatter."""
    if not text.startswith("---"):
        return ()
    end = text.find("\n---", 3)
    if end < 0:
        return ()
    aliases: list[str] = []
    lines = text[3:end].splitlines()
    for i, line in enumerate(lines):
        match = re.match(r"\s*aliases?\s*[:：]\s*(.*)$", line)
        if not match:
            continue
        value = match.group(1).strip().strip("[]")
        if value:
            aliases.extend(v.strip().strip("'\"")
                           for v in re.split(r"[,，、]", value))
        else:  # block list: following "- item" lines
            for follow in lines[i + 1:]:
                item = re.match(r"\s*-\s+(.+)$", follow)
                if not item:
                    break
                aliases.append(item.group(1).strip().strip("'\""))
    seen: dict[str, None] = {}
    for alias in aliases:
        if len(alias) >= 2:
            seen.setdefault(alias, None)
    return tuple(seen)


# ---------------------------------------------------------------------------
# Chinese person / organisation extraction (dictionary + rules, no model).
#
# Precision-oriented by design: a bare surname+given-name string occurs
# inside countless ordinary words （王国， 张开， 李子…), so a person is only
# extracted when a context anchor vouches for it — a title （教授/博士/先生…),
# a speech/action verb （说/表示/提出/负责…), a role label （作者：/联系人：),
# or an explicit caller-supplied dictionary.  Organisations are anchored
# by their suffix （有限公司/大学/研究院/银行…), which is distinctive enough
# to extract bare, with leading function words trimmed off the name.
# ---------------------------------------------------------------------------

_ZH_SURNAMES = (
    "王李张刘陈杨黄赵周吴徐孙胡朱高林何郭马罗梁宋郑谢韩唐冯于董萧程曹袁邓"
    "许傅沈曾彭吕苏卢蒋蔡贾丁魏薛叶阎余潘杜戴夏钟汪田任姜范方石姚谭廖邹熊"
    "金陆郝孔白崔康毛邱秦江史顾侯邵孟龙万段雷钱汤尹黎易常武莫贺赖龚文庞樊"
    "兰殷施陶洪翟安颜倪严牛温芦季俞章鲁葛伍韦申尤毕聂丛焦向柳邢路岳齐沿梅"
    "莫庄辛管祝左涂谷祁时舒耿牟卜路詹关苗凌费纪靳盛童欧甄项曲成游阳裴席卫"
    "查屈鲍位覃霍翁隋植甘景薄单包司柏宁柯阮桂闵欧阳司马")
_ZH_COMPOUND_SURNAMES = (
    "欧阳", "司马", "上官", "诸葛", "夏侯", "皇甫", "尉迟", "公孙", "慕容",
    "长孙", "宇文", "司徒", "司空", "令狐", "东方", "西门", "南宫", "万俟",
    "闻人", "赫连", "澹台", "公冶", "宗政", "濮阳", "淳于", "太叔", "申屠",
    "公孙", "仲孙", "轩辕", "令狐", "钟离", "宇文", "长孙", "慕容", "鲜于",
    "闾丘", "司徒", "司空", "丌官", "司寇", "仉督", "子车", "颛孙", "端木",
    "巫马", "公西", "漆雕", "乐正", "壤驷", "公良", "拓跋", "夹谷", "宰父",
    "谷梁", "晋楚", "闫法", "汝鄢", "涂钦", "段干", "百里", "东郭", "南门",
    "呼延", "归海", "羊舌", "微生", "岳帅", "缑亢", "况后", "有琴", "梁丘",
    "左丘", "东门", "西门", "商牟", "佘佴", "伯赏", "南宫", "墨哈", "谯笪",
    "年爱", "阳佟", "第五", "言福")
# Characters that cannot appear inside a given name in running prose:
# function words, common verbs/nouns that follow a surname by accident.
# Pure function words and place/organisation characters only: common
# given-name characters （小明/长鹏/东/春/新…) must NOT be here or real
# names are rejected.  王国/李子 stay out via 国 and the anchor rules.
_ZH_NAME_STOP = set(
    "的了是在和与及或而但就都也还又再很更最不没为以于从到对被把将让给向"
    "这那他她它们我你您谁什么怎么为什么哪里个年月日时分秒元万亿第上下中"
    "公司大学学院银行集团中心协会政府部门国省市县区乡镇村路街号楼层室"
    "说表示指出认为提出负责主持参加出席发表介绍强调要求希望决定同意")
_ZH_PERSON_TITLES = (
    "教授", "副教授", "博士", "院士", "先生", "女士", "老师", "董事长",
    "总经理", "总裁", "主任", "局长", "部长", "校长", "院长", "书记",
    "市长", "省长", "总监", "经理", "工程师", "研究员", "作家", "记者",
    "律师", "医生", "教练", "主席", "委员", "代表", "同志", "师傅")
_ZH_PERSON_VERBS = (
    "说", "表示", "指出", "认为", "提出", "强调", "介绍", "负责", "主持",
    "参加", "出席", "发表", "宣布", "要求", "希望", "决定", "同意", "主导",
    "创办", "创立", "带领", "指导", "担任", "出任", "当选", "获得", "发现",
    "发明", "撰写", "翻译", "采访", "会见", "拜访", "感谢", "祝贺")
_ZH_ORG_SUFFIXES = (
    "有限责任公司", "股份有限公司", "有限公司", "研究院", "研究所",
    "实验室", "基金会", "委员会", "大学", "学院", "银行", "集团",
    "协会", "学会", "医院", "公司", "中心", "政府", "法院", "检察院")
# Leading characters trimmed from an organisation name: pronouns,
# prepositions and verbs that precede it in a sentence, never part of it.
# Only pure function words / sentence glue: characters that occur in
# real organisation stems （建设/工业/合作/总部…) must NOT be here, or
# 中国建设银行 would be trimmed to nothing.
_ZH_ORG_LEAD_STOP = set(
    "的了是在和与及或而但就都也还又再不没为以于从到对被把将让给向这那"
    "他她它们我你您谁个加入就读来自前往访问参观")
# Whole-name false positives the suffix rule would otherwise emit.
_ZH_ORG_BLACKLIST = {"中心", "公司", "大学", "银行", "集团", "协会",
                     "学会", "医院", "政府", "法院", "学院", "委员会"}
# Generic noun phrases that precede an organisation in prose but are
# never its name's head （研究项目清华大学 -> 清华大学）.  Only stripped
# from the very front, so 中国建设银行 / 国家开发银行 are untouched.
_ZH_ORG_LEAD_WORDS = (
    "研究项目", "研究课题", "研究", "项目", "课题", "关于", "有关",
    "工作", "学习", "生活", "问题", "方法", "系统", "技术", "产品",
    "服务", "市场", "行业", "领域", "方面", "情况", "内容", "信息",
    "数据", "资源", "平台", "环境", "过程", "结果", "发展", "管理",
    "教育", "培训", "活动", "会议", "报告", "文章", "论文", "资料",
    "文件", "材料", "记录", "笔记", "总结", "计划", "方案", "策略",
    "目标", "任务", "需求", "标准", "规则", "制度", "政策", "经济",
    "社会", "文化", "科学", "人工智能", "机器学习", "深度学习")


_ZH_TITLE_LEAD = set("教授博先女士师董总经裁主局部校院书市省监工研作记律医教"
                     "席委代同")


def _zh_name_candidate(surname: str, given: str) -> str | None:
    if not given or any(c in _ZH_NAME_STOP for c in given):
        return None
    # 李靖教授表示 must not yield 李靖教 via the verb channel: a second
    # given character that starts a title is the title, not the name
    # (the title channel already captured the real name).
    if len(given) == 2 and given[1] in _ZH_TITLE_LEAD:
        return None
    return surname + given


def extract_zh_persons(text: str,
                       known_persons: tuple[str, ...] | list[str] = ()
                       ) -> set[str]:
    """Chinese person names in *text* (dictionary + anchored rules).

    ``known_persons`` is the caller's dictionary: exact mentions count
    with no anchor needed.  Rule extraction needs a title, verb or
    role-label anchor next to a surname+1-2 given characters.
    """
    found = {name for name in known_persons
             if len(name) >= 2 and name in text}
    surnames = sorted(set(_ZH_COMPOUND_SURNAMES),
                      key=len, reverse=True) + list(_ZH_SURNAMES)
    surname_alt = "|".join(map(re.escape, surnames))
    titles = "|".join(_ZH_PERSON_TITLES)
    verbs = "|".join(sorted(_ZH_PERSON_VERBS, key=len, reverse=True))
    # Name + title: 李靖教授 / 王小明博士 (given name 1-2 chars; the
    # 2-char form is tried first but rejected if it eats a stop char,
    # so 李靖教授 does not become 李靖教).
    for match in re.finditer(
            rf"({surname_alt})([\u4e00-\u9fff]{{1,2}}?)(?:{titles})", text):
        name = _zh_name_candidate(match.group(1), match.group(2))
        if name:
            found.add(name)
    # Name + speech/action verb: 张伟表示 / 刘洋提出.  Prefer the
    # longest given name that leaves a real verb standing.
    for match in re.finditer(
            rf"({surname_alt})([\u4e00-\u9fff]{{1,2}}?)(?:{verbs})", text):
        name = _zh_name_candidate(match.group(1), match.group(2))
        if name:
            found.add(name)
    # Role label: 作者：李靖 / 联系人 王小明 / 负责人：赵长鹏.
    for match in re.finditer(
            r"(?:作者|联系人|负责人|主讲人|报告人|创始人|编辑|译者|"
            r"姓名|嘉宾|专家|学者)\s*[:：]?\s*"
            rf"({surname_alt})([\u4e00-\u9fff]{{1,2}})", text):
        given = match.group(2)
        # A trailing stop char means the real name was one char shorter.
        while given and given[-1] in _ZH_NAME_STOP:
            given = given[:-1]
        name = _zh_name_candidate(match.group(1), given)
        if name:
            found.add(name)
    # 由X负责/主导/创办, 与X合作/会面: left anchor + name.
    for match in re.finditer(
            rf"(?:由|与|和|同|向|拜访|会见|感谢)({surname_alt})"
            r"([\u4e00-\u9fff]{1,2}?)(?:负责|主导|创办|创立|合作|会面|"
            r"讨论|交流|一起|共同)", text):
        name = _zh_name_candidate(match.group(1), match.group(2))
        if name:
            found.add(name)
    return found


def extract_zh_orgs(text: str,
                    known_orgs: tuple[str, ...] | list[str] = ()
                    ) -> set[str]:
    """Chinese organisation names in *text* (suffix rules + dictionary).

    A name is 1-12 name characters plus a distinctive suffix
    （有限公司/大学/研究院/银行/基金会…); leading function words and
    sentence verbs are trimmed, and a candidate whose stem is only
    stop characters is dropped.
    """
    found = {name for name in known_orgs
             if len(name) >= 2 and name in text}
    suffix_alt = "|".join(sorted(_ZH_ORG_SUFFIXES, key=len, reverse=True))
    for match in re.finditer(
            rf"([\u4e00-\u9fffA-Za-z0-9]{{1,12}}?(?:{suffix_alt}))", text):
        name = match.group(1)
        # Trim leading sentence glue one char at a time, but never
        # eat into the suffix itself.
        suffix = next(s for s in sorted(_ZH_ORG_SUFFIXES, key=len,
                                        reverse=True)
                      if name.endswith(s))
        stem = name[:-len(suffix)]
        # The match may start mid-sentence; everything up to the last
        # function word is sentence glue, not part of the name
        # （关于人工智能的研究项目清华大学 -> 清华大学）.
        cut = max((stem.rfind(c) for c in _ZH_ORG_LEAD_STOP), default=-1)
        if cut >= 0:
            stem = stem[cut + 1:]
        while stem and stem[0] in _ZH_ORG_LEAD_STOP:
            stem = stem[1:]
        changed = True
        while changed:
            changed = False
            for word in _ZH_ORG_LEAD_WORDS:
                if stem.startswith(word) and len(stem) > len(word):
                    stem = stem[len(word):]
                    changed = True
        # A stem ending in a stop char means the regex swallowed a
        # verb phrase (e.g. 研究了图灵研究院 -> stem 研究了图灵）.
        while stem and stem[-1] in _ZH_NAME_STOP:
            stem = stem[:-1]
        if not stem or all(c in _ZH_ORG_LEAD_STOP for c in stem):
            continue
        candidate = stem + suffix
        # 深圳市反洗钱研究院有限公司: the lazy match stops at 研究院;
        # extend over a directly following second suffix.
        rest = text[match.end():]
        for extra in sorted(_ZH_ORG_SUFFIXES, key=len, reverse=True):
            if rest.startswith(extra):
                candidate += extra
                break
        if candidate not in _ZH_ORG_BLACKLIST and len(candidate) >= 3:
            found.add(candidate)
    # English organisations: Capitalised words + Inc/Ltd/University/…
    for match in re.finditer(
            r"\b((?:[A-Z][A-Za-z0-9&.\-]*\s+){0,3}"
            r"(?:Inc|Ltd|LLC|Corp|University|Institute|Laboratory|"
            r"Foundation|Bank|Group|Technologies|Systems))\b", text):
        name = match.group(1).strip()
        if len(name) >= 4 and " " in name:
            found.add(name)
    return found


def extract_zh_entities(
        text: str,
        known_persons: tuple[str, ...] | list[str] = (),
        known_orgs: tuple[str, ...] | list[str] = (),
) -> dict[str, set[str]]:
    """``{"persons": {...}, "orgs": {...}}`` for one document's text."""
    return {"persons": extract_zh_persons(text, known_persons),
            "orgs": extract_zh_orgs(text, known_orgs)}


def sanitise(text: str) -> str:
    """Redact credential-looking strings before indexing.

    This is defence in depth, not a substitute for reviewing a corpus before
    publishing it.  See docs/PRIVACY.md.
    """
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub("[REDACTED]", text)
    return text


def load_markdown_corpus(root: str | Path, *, max_chars: int = 20_000) -> list[Document]:
    """Load every ``.md`` file under *root* as a :class:`Document`.

    The label is the first directory below the root, which makes a folder
    layout such as ``finance/``, ``ai/``, ``security/`` act as categories.
    """
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"corpus directory not found: {root}")

    documents: list[Document] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS
                             and not d.startswith(".") and not is_sensitive_path(d))
        for filename in sorted(filenames):
            if not filename.lower().endswith(".md") or is_sensitive_path(filename):
                continue
            path = Path(dirpath) / filename
            try:
                raw = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue  # file vanished or unreadable mid-scan: skip, never crash
            if len(raw.strip()) < 20:
                continue
            text = sanitise(raw)[:max_chars]
            headings = tuple(h.strip() for h in re.findall(r"^#{1,3}\s+(.+)$", text, re.M))
            title = headings[0] if headings else path.stem.replace("-", " ").replace("_", " ")
            rel = path.relative_to(root).as_posix()
            parts = rel.split("/")
            label = parts[0] if len(parts) > 1 else "root"
            source = source_kind_for_path([root.name, *parts], root.name)
            if source == "seed_skill":
                # Isolated namespace: seed skills teach method, they are
                # not facts about the person (see trust.is_seed_skill).
                label = SEED_SKILL_LABEL
                rel = f"{SEED_SKILL_LABEL}/{rel}"
            scan = annotate_trust(text, source)
            documents.append(Document(
                rel, label, title, headings, text,
                trust=scan["trust"], source=source, risk=scan["risk"],
                risk_flags=tuple(scan["risk_flags"]),
                aliases=parse_aliases(text)))

    if len(documents) < 4:
        raise ValueError(f"corpus too small: {len(documents)} documents (need at least 4)")
    return documents


def chunk_document(text: str, *, target_chars: int = 260, max_chars: int = 900) -> list[str]:
    """Split a document into paragraph chunks for chunk-level retrieval."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if len(p.strip()) >= 15]
    chunks: list[str] = []
    buf = ""
    for para in paragraphs:
        if len(buf) + len(para) < target_chars:
            buf = f"{buf}\n{para}" if buf else para
        else:
            if buf:
                chunks.append(buf)
            buf = para[:max_chars]
    if buf:
        chunks.append(buf)
    return chunks or [text[:max_chars]]
