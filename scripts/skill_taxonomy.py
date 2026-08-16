"""
Skill taxonomy for TOPIK II weakness analysis.

Single source of truth for question skill tagging. Imported by:
  - tag_questions.py   (fills skill_group / skill_tag columns in MySQL)
  - ai_service.py      (groups results by skill for the weakness report)

Two levels:
  skill_group : coarse bucket for the high-level weakness summary
                (grammar / vocabulary / reading / listening / writing)
  skill_tag   : fine sub-skill for the detailed diagnosis

Real exam questions (topik_questions) are tagged DETERMINISTICALLY from
(section, question_no) because TOPIK II has a fixed question-type structure.
Handcrafted quiz questions (question_bank) are tagged by Gemini into a
constrained grammar/vocabulary sub-skill enum (see GRAMMAR_TAGS / VOCAB_TAGS).
"""

# ── Human-readable labels (Korean + English) for every tag ──────────────────
# Used by the weakness report so the LLM (and UI) can name the weak skill.
TAG_LABELS = {
    # Listening (positional)
    "l_picture":         ("일치하는 그림·그래프",   "Matching picture / graph"),
    "l_response":        ("이어질 말",              "Completing the dialogue"),
    "l_action":          ("이어서 할 행동",         "Next action"),
    "l_detail":          ("내용 일치 (듣기)",       "Listening detail comprehension"),
    "l_main_idea":       ("중심 생각 (듣기)",       "Listening main idea"),
    "l_advanced":        ("긴 담화 이해 (강연·인터뷰)", "Long discourse / lecture comprehension"),
    # Reading (positional)
    "r_grammar_blank":   ("빈칸 문법",              "Grammar fill-in-the-blank"),
    "r_synonym":         ("유의어·의미",            "Synonym / meaning match"),
    "r_topic":           ("화제·광고·안내",         "Topic of ad / notice"),
    "r_detail":          ("내용 일치 (읽기)",       "Reading detail match"),
    "r_order":           ("순서 배열",              "Sentence ordering"),
    "r_blank_infer":     ("빈칸 추론",              "Blank inference"),
    "r_paired_mid":      ("중급 지문 세트",         "Intermediate passage set"),
    "r_headline":        ("신문 기사 제목 해석",    "News headline interpretation"),
    "r_blank_advanced":  ("빈칸 추론 (고급)",       "Advanced blank inference"),
    "r_detail_advanced": ("내용 일치 (고급)",       "Advanced detail match"),
    "r_theme":           ("주제·글의 목적",         "Theme / purpose of text"),
    "r_insert":          ("문장 삽입",              "Sentence insertion"),
    "r_paired_advanced": ("고급 지문 세트",         "Advanced passage set"),
    # Grammar sub-skills (question_bank)
    "g_connective":      ("연결어미",               "Connective endings"),
    "g_aux_verb":        ("보조용언·시제",          "Auxiliary verbs / tense-aspect"),
    "g_expression":      ("문법 표현",              "Grammar expressions / patterns"),
    "g_ending":          ("종결·필수 표현",         "Sentence-final / obligation forms"),
    # Vocabulary sub-skills (question_bank)
    "v_synonym":         ("유의어 구별",            "Distinguishing synonyms"),
    "v_sino":            ("한자어 어휘",            "Sino-Korean vocabulary"),
    "v_collocation":     ("연어·관용 표현",         "Collocations / set phrases"),
    # Writing
    "w_blank":           ("빈칸 쓰기 (51·52)",      "Fill-in writing (51/52)"),
    "w_essay":           ("작문 (53·54)",           "Essay writing (53/54)"),
}

# Which coarse group each tag rolls up into.
TAG_GROUP = {
    **{t: "listening"  for t in ["l_picture", "l_response", "l_action",
                                 "l_detail", "l_main_idea", "l_advanced"]},
    **{t: "reading"    for t in ["r_grammar_blank", "r_synonym", "r_topic",
                                 "r_detail", "r_order", "r_blank_infer",
                                 "r_paired_mid", "r_headline", "r_blank_advanced",
                                 "r_detail_advanced", "r_theme", "r_insert",
                                 "r_paired_advanced"]},
    **{t: "grammar"    for t in ["g_connective", "g_aux_verb",
                                 "g_expression", "g_ending"]},
    **{t: "vocabulary" for t in ["v_synonym", "v_sino", "v_collocation"]},
    **{t: "writing"    for t in ["w_blank", "w_essay"]},
}

# ── Enums used by the Gemini tagger for question_bank ───────────────────────
GRAMMAR_TAGS = ["g_connective", "g_aux_verb", "g_expression", "g_ending"]
VOCAB_TAGS   = ["v_synonym", "v_sino", "v_collocation"]


def listening_tag(question_no: int) -> str:
    """Standard TOPIK II 듣기 question-type by position (1-50)."""
    n = question_no
    if 1  <= n <= 3:  return "l_picture"
    if 4  <= n <= 8:  return "l_response"
    if 9  <= n <= 12: return "l_action"
    if 13 <= n <= 16: return "l_detail"
    if 17 <= n <= 20: return "l_main_idea"
    return "l_advanced"           # 21-50: lectures, interviews, documentaries


def reading_tag(question_no: int) -> str:
    """Standard TOPIK II 읽기 question-type by position (1-50)."""
    n = question_no
    if 1  <= n <= 2:  return "r_grammar_blank"
    if 3  <= n <= 4:  return "r_synonym"
    if 5  <= n <= 8:  return "r_topic"
    if 9  <= n <= 12: return "r_detail"
    if 13 <= n <= 15: return "r_order"
    if 16 <= n <= 18: return "r_blank_infer"
    if 19 <= n <= 24: return "r_paired_mid"
    if 25 <= n <= 27: return "r_headline"
    if 28 <= n <= 31: return "r_blank_advanced"
    if 32 <= n <= 34: return "r_detail_advanced"
    if 35 <= n <= 38: return "r_theme"
    if 39 <= n <= 41: return "r_insert"
    return "r_paired_advanced"    # 42-50


def writing_tag(question_no: int) -> str:
    """TOPIK II 쓰기: 51-52 fill-in, 53-54 essay."""
    return "w_blank" if question_no in (51, 52) else "w_essay"


def positional_tag(section: str, question_no: int) -> str | None:
    """Deterministic tag for real exam questions from (section, question_no)."""
    if section == "listening": return listening_tag(question_no)
    if section == "reading":   return reading_tag(question_no)
    if section == "writing":   return writing_tag(question_no)
    return None


def label(tag: str, lang: str = "en") -> str:
    """Human label for a tag. lang='ko' or 'en'."""
    ko, en = TAG_LABELS.get(tag, (tag, tag))
    return ko if lang == "ko" else en
