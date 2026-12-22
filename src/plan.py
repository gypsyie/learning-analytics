"""Links the risk model to the study assistant: a student's risk drivers become a study plan."""
import re

from . import llm, rag

TOPICS = {
    "PreviousGrade": ("Strengthen the basics", "revise weak subjects active recall spaced repetition practice"),
    "AttendanceRate": ("Attendance", "attendance requirement why attendance matters catching up missed lessons"),
    "StudyHoursPerWeek": ("Study time", "planning your week study blocks weekly schedule timetable"),
    "AssignmentsCompleted": ("Assignments", "late work extensions assignment deadlines handing in"),
    "DisciplinaryActions": ("Support and conduct", "academic support services advisor counselling help"),
}
DEFAULT_TOPIC = ("Keep the routine going", "exam preparation weekly revision active recall")

PLAN_SYSTEM = (
    "You write a short personalised study plan for a secondary school student, for their teacher or advisor to share. "
    "Take every piece of study advice ONLY from the numbered course passages and cite it as [1], [2]. "
    "You may quote the student's own figures from the profile. "
    "Do not predict that the student will fail, and do not give medical or psychological advice. "
    "Format: one plain sentence on the situation, then one short section per focus area with two or three concrete "
    "steps, then a single line starting 'This week:'. Under 250 words, no emojis."
)


def _fmt(value):
    value = float(value)
    return f"{value:.0f}" if abs(value - round(value)) < 0.05 else f"{value:.1f}"


def focus_columns(drivers, limit=3):
    """Columns that raise this student's risk the most, restricted to those with course advice."""
    rows = drivers[(drivers["effect"] > 0.01) & drivers["column"].isin(TOPICS)]
    return list(rows["column"].head(limit))


def student_context(result, drivers, focus):
    parts = [f"risk level {result['RiskTier']} (risk score {result['RiskProbability']:.2f} on a 0 to 1 scale), "
             f"predicted final grade {result['PredictedGrade']:.0f}"]
    for col in focus:
        r = drivers[drivers["column"] == col].iloc[0]
        parts.append(f"{r['label'].lower()} is {_fmt(r['value'])} against a typical {_fmt(r['typical'])}")
    return "Student profile: " + "; ".join(parts) + "."


def _key(chunk):
    return (chunk.source, chunk.section, chunk.text[:60])


def build_plan(index, result, drivers, api_key=None, model=llm.DEFAULT_MODEL):
    """Return dict(plan, sources, mode, note, context)."""
    focus = focus_columns(drivers)
    topics = [(c,) + TOPICS[c] for c in focus] or [(None,) + DEFAULT_TOPIC]
    numbering, sources, groups = {}, [], []
    for col, title, query in topics:
        hits = [h for h in index.search(query, k=3) if h["score"] >= rag.MIN_SCORE][:2]
        for h in hits:
            if _key(h["chunk"]) not in numbering:
                numbering[_key(h["chunk"])] = len(sources) + 1
                sources.append(h)
        groups.append((col, title, query, hits))
    context = student_context(result, drivers, focus)
    if not sources:
        return {"plan": "No matching passages were found in the course materials for this student.",
                "sources": [], "mode": "refused", "note": "", "context": context}

    note, plan = "", None
    if api_key:
        passages = "\n\n".join(f"[{i}] ({h['chunk'].source}, {h['chunk'].section})\n{rag.clean_md(h['chunk'].text)}"
                               for i, h in enumerate(sources, start=1))
        areas = ", ".join(t for _, t, _, _ in groups)
        prompt = f"{context}\nFocus areas: {areas}.\n\nCourse passages:\n{passages}"
        try:
            plan, mode = llm.generate(api_key, model, PLAN_SYSTEM, prompt, max_tokens=900), "gemini"
        except llm.LLMError as err:
            note = f"Gemini was unavailable ({err}), so the plan below is taken directly from the materials."
    if plan is None:
        mode, blocks = "extractive", []
        for col, title, query, hits in groups:
            if not hits:
                continue
            text = rag.answer_extractive(index, query, hits, max_sentences=2)
            local = {i: numbering[_key(h["chunk"])] for i, h in enumerate(hits, start=1)}
            text = re.sub(r"\[(\d+)\]", lambda m: f"[{local.get(int(m.group(1)), int(m.group(1)))}]", text)
            if col:
                r = drivers[drivers["column"] == col].iloc[0]
                lead = f"{r['label']} is {_fmt(r['value'])} against a typical {_fmt(r['typical'])}."
            else:
                lead = "No single factor stands out for this student."
            blocks.append(f"**{title}.** {lead}\n\n{text}")
        plan = "\n\n".join(blocks)
    plan, sources = _keep_cited(plan, sources)
    return {"plan": plan, "sources": sources, "mode": mode, "note": note, "context": context}


def _keep_cited(plan, sources):
    """Drop passages the plan never cites and renumber the rest from 1."""
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", plan) if 1 <= int(n) <= len(sources)})
    if not cited:
        return plan, sources
    new = {old: i for i, old in enumerate(cited, start=1)}
    plan = re.sub(r"\[(\d+)\]", lambda m: f"[{new[int(m.group(1))]}]" if int(m.group(1)) in new else m.group(0), plan)
    return plan, [sources[old - 1] for old in cited]
