"""
Tag every question with a skill_group + skill_tag for weakness analysis.

  - topik_questions  → deterministic tag from (section, question_no)   [no API]
  - question_bank    → Gemini classifies grammar/vocab sub-skill        [batched]

Idempotent: safe to re-run. Adds the columns if missing, then (re)tags.
Run:  python scripts/tag_questions.py
      python scripts/tag_questions.py --retag   (overwrite existing tags too)
"""
import os, re, sys, time
sys.path.insert(0, os.path.dirname(__file__))
from dotenv import load_dotenv
from db import get_mysql
import skill_taxonomy as tax

load_dotenv()

RETAG = "--retag" in sys.argv


# ── schema migration ────────────────────────────────────────────────────────
def ensure_columns(cur, table):
    cur.execute("""
        SELECT column_name AS cn FROM information_schema.columns
        WHERE table_schema = DATABASE() AND table_name = %s
    """, (table,))
    cols = {r["cn"] for r in cur.fetchall()}
    if "skill_group" not in cols:
        cur.execute(f"ALTER TABLE {table} ADD COLUMN skill_group VARCHAR(20) NULL")
        print(f"  + {table}.skill_group added")
    if "skill_tag" not in cols:
        cur.execute(f"ALTER TABLE {table} ADD COLUMN skill_tag VARCHAR(40) NULL")
        print(f"  + {table}.skill_tag added")


# ── real exam: deterministic positional tagging ─────────────────────────────
def tag_topik_questions(conn):
    cur = conn.cursor()
    where = "" if RETAG else "WHERE skill_tag IS NULL"
    cur.execute(f"SELECT id, section, question_no FROM topik_questions {where}")
    rows = cur.fetchall()
    n = 0
    for r in rows:
        tag = tax.positional_tag(r["section"], r["question_no"])
        if not tag:
            continue
        cur.execute(
            "UPDATE topik_questions SET skill_group=%s, skill_tag=%s WHERE id=%s",
            (tax.TAG_GROUP[tag], tag, r["id"]),
        )
        n += 1
    conn.commit()
    cur.close()
    print(f"✅ topik_questions: tagged {n} rows (positional)")


def tag_writing_questions(conn):
    cur = conn.cursor()
    ensure_columns(cur, "topik_writing_questions")
    where = "" if RETAG else "WHERE skill_tag IS NULL"
    cur.execute(f"SELECT id, question_no FROM topik_writing_questions {where}")
    rows = cur.fetchall()
    for r in rows:
        tag = tax.writing_tag(r["question_no"])
        cur.execute("UPDATE topik_writing_questions SET skill_group=%s, skill_tag=%s WHERE id=%s",
                    (tax.TAG_GROUP[tag], tag, r["id"]))
    conn.commit()
    cur.close()
    print(f"✅ topik_writing_questions: tagged {len(rows)} rows (positional)")


# ── question_bank: Gemini sub-skill classification ──────────────────────────
def gemini_classify(questions, enum, group_hint):
    """questions: list of dicts with q/opts. enum: allowed tags. Returns list of tags."""
    from google import genai
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

    labels = "\n".join(f"  {t} = {tax.label(t,'ko')} ({tax.label(t,'en')})" for t in enum)
    qlist = ""
    for i, q in enumerate(questions):
        opts = " / ".join(q["opts"])
        qlist += f"Q{i+1}: {q['q']}  [options: {opts}]\n"

    prompt = f"""You are a TOPIK II item classifier. Classify each Korean {group_hint} question
into exactly ONE skill tag from this list:
{labels}

Questions:
{qlist}
Reply with ONLY a comma-separated list of tags, one per question, in order.
Example: {enum[0]},{enum[1] if len(enum)>1 else enum[0]},{enum[0]}
Your answer:"""

    res = client.models.generate_content(model="gemini-2.5-flash-lite", contents=prompt)
    raw = [t.strip() for t in res.text.strip().split(",")]
    out = []
    for i in range(len(questions)):
        t = raw[i] if i < len(raw) else ""
        out.append(t if t in enum else enum[0])  # fall back to first enum on garbage
    return out


def tag_question_bank(conn):
    cur = conn.cursor()
    where = "" if RETAG else "WHERE skill_tag IS NULL"
    cur.execute(f"SELECT id, question, opt1, opt2, opt3, opt4, section FROM question_bank {where}")
    rows = cur.fetchall()
    if not rows:
        print("✅ question_bank: nothing to tag")
        cur.close()
        return

    # grammar-section → grammar enum; everything else (vocab/reading cloze) →
    # combined enum so the model can pick grammar OR vocab, whichever it tests.
    buckets = {"grammar": [], "other": []}
    for r in rows:
        (buckets["grammar"] if r["section"] == "grammar" else buckets["other"]).append(r)

    plans = [
        ("grammar", buckets["grammar"], tax.GRAMMAR_TAGS, "grammar"),
        ("other",   buckets["other"],   tax.GRAMMAR_TAGS + tax.VOCAB_TAGS, "vocabulary/grammar cloze"),
    ]

    total = 0
    for name, bucket, enum, hint in plans:
        if not bucket:
            continue
        # batch of 10 to keep prompts small and within quota
        for start in range(0, len(bucket), 10):
            chunk = bucket[start:start + 10]
            payload = [{"q": r["question"],
                        "opts": [r["opt1"], r["opt2"], r["opt3"], r["opt4"]]} for r in chunk]
            try:
                tags = gemini_classify(payload, enum, hint)
            except Exception as e:
                print(f"  ⚠️ Gemini failed on {name} batch {start}: {e}")
                time.sleep(2)
                continue
            for r, tag in zip(chunk, tags):
                cur.execute("UPDATE question_bank SET skill_group=%s, skill_tag=%s WHERE id=%s",
                            (tax.TAG_GROUP[tag], tag, r["id"]))
                total += 1
            conn.commit()
            time.sleep(1)  # gentle on rate limit
    cur.close()
    print(f"✅ question_bank: tagged {total} rows (Gemini)")


def summary(conn):
    cur = conn.cursor()
    print("\n── Tag distribution ──")
    for table in ("topik_questions", "question_bank", "topik_writing_questions"):
        try:
            cur.execute(f"SELECT skill_group, skill_tag, COUNT(*) c FROM {table} "
                        f"GROUP BY skill_group, skill_tag ORDER BY skill_group, skill_tag")
            print(f"\n{table}:")
            for r in cur.fetchall():
                g, t = r["skill_group"], r["skill_tag"]
                lbl = tax.label(t, "en") if t else "—"
                print(f"  {g or '—':11} {t or '(untagged)':20} {r['c']:>3}  {lbl}")
        except Exception as e:
            print(f"  {table}: {e}")
    cur.close()


def main():
    conn = get_mysql()
    cur = conn.cursor()
    print("── ensuring columns ──")
    ensure_columns(cur, "topik_questions")
    ensure_columns(cur, "question_bank")
    conn.commit()
    cur.close()

    tag_topik_questions(conn)
    tag_writing_questions(conn)
    tag_question_bank(conn)
    summary(conn)
    conn.close()
    print("\n🎉 Tagging complete.")


if __name__ == "__main__":
    main()
