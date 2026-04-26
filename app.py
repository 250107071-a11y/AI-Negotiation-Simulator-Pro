
import json
import re
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

# =============================
# CONFIG
# =============================
st.set_page_config(
    page_title="AI Negotiation Simulator Pro",
    page_icon="🤝",
    layout="wide",
    initial_sidebar_state="expanded"
)

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3.2"
HISTORY_FILE = Path("negotiation_history.json")

SCENARIOS = {
    "Salary Negotiation": {
        "icon": "💼",
        "ai_role": "HR Manager",
        "goal": "Convince HR to improve the salary offer.",
        "opening": "Thank you for your interview. We can offer you $1000 per month. What do you think?",
        "context": "The user is a job candidate trying to negotiate salary politely and professionally.",
        "difficulty": "Medium"
    },
    "Refund Negotiation": {
        "icon": "🧾",
        "ai_role": "Customer Support Agent",
        "goal": "Convince support to approve a refund.",
        "opening": "I understand your concern, but our policy says this purchase is not refundable.",
        "context": "The user is a customer requesting a fair refund for a failed product or service.",
        "difficulty": "Easy"
    },
    "Rent Negotiation": {
        "icon": "🏠",
        "ai_role": "Landlord",
        "goal": "Negotiate lower rent or better payment terms.",
        "opening": "The rent price is fixed. I already have other people interested in the apartment.",
        "context": "The user is a tenant trying to negotiate rent using respectful and practical arguments.",
        "difficulty": "Medium"
    },
    "Business Deal Negotiation": {
        "icon": "📈",
        "ai_role": "Business Partner",
        "goal": "Negotiate better price, deadline, or deal conditions.",
        "opening": "Your proposal is interesting, but your price is too high for our budget.",
        "context": "The user is negotiating a business deal and must create win-win value.",
        "difficulty": "Hard"
    },
    "Project Defense Negotiation": {
        "icon": "🎓",
        "ai_role": "Strict Professor",
        "goal": "Convince the professor that your final project deserves a high grade.",
        "opening": "Your idea sounds interesting, but I need to see why it is complex and original enough for a high score.",
        "context": "The user is defending a university AI final project and must justify originality, complexity, and usefulness.",
        "difficulty": "Hard"
    }
}

SKILL_KEYWORDS = {
    "confidence": ["i believe", "i can", "i am confident", "i deserve", "i propose", "my goal", "i would like"],
    "logic": ["because", "therefore", "for example", "data", "result", "evidence", "experience", "based on", "reason"],
    "persuasion": ["value", "benefit", "win-win", "fair", "reasonable", "advantage", "improve", "solve", "offer"],
    "empathy": ["i understand", "i appreciate", "i respect", "your concern", "your perspective", "together", "both sides"]
}


# =============================
# STORAGE
# =============================
def load_history():
    if HISTORY_FILE.exists():
        try:
            return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        except Exception:
            return []
    return []


def save_history(history):
    HISTORY_FILE.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")


# =============================
# AI FUNCTIONS
# =============================
def call_ollama(prompt: str, model: str = MODEL_NAME) -> str:
    try:
        r = requests.post(
            OLLAMA_URL,
            json={"model": model, "prompt": prompt, "stream": False},
            timeout=180
        )
        r.raise_for_status()
        return r.json().get("response", "").strip()
    except Exception as e:
        return f"[LOCAL_AI_ERROR] {e}"


def fallback_reply(scenario_name: str, user_text: str) -> str:
    text = user_text.lower()
    if len(text.split()) < 5:
        return "That is too short. Can you explain your request clearly and give one strong reason?"
    if "because" in text or "experience" in text or "evidence" in text:
        base = "That is a stronger argument, but I still need to understand the concrete value for my side."
    elif "understand" in text or "appreciate" in text:
        base = "I appreciate your respectful tone, but respect alone is not enough. I need a practical reason."
    else:
        base = "I hear you, but I am not convinced yet."
    return base + " What specific evidence or compromise can you offer?"


def ai_reply(scenario_name: str, conversation: list[dict]) -> str:
    scenario = SCENARIOS[scenario_name]
    conversation_text = "\n".join([f"{m['role']}: {m['content']}" for m in conversation[-10:]])

    prompt = f"""
You are acting inside an AI negotiation training simulator.

Scenario: {scenario_name}
Your role: {scenario['ai_role']}
Context: {scenario['context']}
User goal: {scenario['goal']}
Difficulty: {scenario['difficulty']}

Rules:
- Stay fully in character.
- Be realistic and challenging, not too easy.
- Do not mention that you are an AI.
- Reply in 40-90 words.
- Ask one direct follow-up question.
- If the user gives weak arguments, push back.
- If the user gives strong evidence and empathy, become slightly more open.

Conversation:
{conversation_text}

Now respond as {scenario['ai_role']}.
"""
    result = call_ollama(prompt)
    if result.startswith("[LOCAL_AI_ERROR]") or len(result.strip()) < 5:
        last_user = next((m["content"] for m in reversed(conversation) if m["role"] == "User"), "")
        return fallback_reply(scenario_name, last_user)
    return result


# =============================
# SCORING
# =============================
def keyword_score(text: str, category: str) -> int:
    lower = text.lower()
    count = sum(lower.count(k) for k in SKILL_KEYWORDS[category])
    return min(10, max(1, 2 + count * 2 + len(text.split()) // 35))


def rule_based_score(user_messages: list[str]) -> dict:
    text = "\n".join(user_messages).strip()
    word_count = len(text.split())

    if word_count == 0:
        return {
            "confidence": 1,
            "logic": 1,
            "persuasion": 1,
            "empathy": 1,
            "final_score": 1,
            "level": "No attempt",
            "strengths": ["No clear strengths yet."],
            "weaknesses": ["You did not provide negotiation content."],
            "advice": "Write at least 2-3 clear sentences. State your goal, give evidence, and show respect for the other side."
        }

    confidence = keyword_score(text, "confidence")
    logic = keyword_score(text, "logic")
    persuasion = keyword_score(text, "persuasion")
    empathy = keyword_score(text, "empathy")

    if word_count < 10:
        confidence = min(confidence, 3)
        logic = min(logic, 2)
        persuasion = min(persuasion, 2)
        empathy = min(empathy, 2)

    if word_count >= 40:
        confidence += 1
        logic += 1
    if "because" in text.lower() and ("understand" in text.lower() or "appreciate" in text.lower()):
        persuasion += 2
        empathy += 1

    confidence = min(10, confidence)
    logic = min(10, logic)
    persuasion = min(10, persuasion)
    empathy = min(10, empathy)
    final = round((confidence + logic + persuasion + empathy) / 4, 1)

    if final >= 8:
        level = "Strong negotiator"
    elif final >= 6:
        level = "Good attempt"
    elif final >= 4:
        level = "Needs improvement"
    else:
        level = "Weak negotiation"

    strengths = []
    weaknesses = []
    if confidence >= 6:
        strengths.append("You expressed your position with confidence.")
    else:
        weaknesses.append("Your request needs to sound clearer and more confident.")

    if logic >= 6:
        strengths.append("You used reasoning or evidence.")
    else:
        weaknesses.append("You need stronger evidence, examples, or results.")

    if persuasion >= 6:
        strengths.append("You explained value or benefit.")
    else:
        weaknesses.append("You need to show why the other side should agree.")

    if empathy >= 6:
        strengths.append("You considered the other side's perspective.")
    else:
        weaknesses.append("You should acknowledge the other side's concerns more.")

    if not strengths:
        strengths = ["You started the negotiation, which is the first step."]
    if not weaknesses:
        weaknesses = ["You can still improve by adding more specific examples."]

    return {
        "confidence": confidence,
        "logic": logic,
        "persuasion": persuasion,
        "empathy": empathy,
        "final_score": final,
        "level": level,
        "strengths": strengths,
        "weaknesses": weaknesses,
        "advice": "Best structure: 1) acknowledge the other side, 2) state your goal, 3) give evidence, 4) explain mutual benefit, 5) ask for a specific outcome."
    }


def ai_score(scenario_name: str, user_messages: list[str]) -> dict:
    base = rule_based_score(user_messages)
    text = "\n".join(user_messages).strip()
    if len(text.split()) < 8:
        return base

    prompt = f"""
You are a strict negotiation coach.

Scenario: {scenario_name}
User negotiation messages:
{text}

Evaluate the user. Return ONLY valid JSON:
{{
  "confidence": integer 1-10,
  "logic": integer 1-10,
  "persuasion": integer 1-10,
  "empathy": integer 1-10,
  "final_score": number 1-10,
  "level": "short level name",
  "strengths": ["specific strength 1", "specific strength 2"],
  "weaknesses": ["specific weakness 1", "specific weakness 2"],
  "advice": "specific improvement advice"
}}

Be strict:
- If the user wrote almost nothing, score 1-2.
- High score requires evidence, clear ask, empathy, and win-win framing.
- Do not give high scores for short generic messages.
"""
    raw = call_ollama(prompt)
    if raw.startswith("[LOCAL_AI_ERROR]"):
        return base

    try:
        start = raw.find("{")
        end = raw.rfind("}") + 1
        data = json.loads(raw[start:end])
        for key in ["confidence", "logic", "persuasion", "empathy"]:
            data[key] = int(max(1, min(10, data.get(key, base[key]))))
        data["final_score"] = round(float(data.get("final_score", base["final_score"])), 1)
        data["level"] = data.get("level", base["level"])
        data["strengths"] = data.get("strengths", base["strengths"])
        data["weaknesses"] = data.get("weaknesses", base["weaknesses"])
        data["advice"] = data.get("advice", base["advice"])
        return data
    except Exception:
        return base


# =============================
# UI HELPERS
# =============================
def reset_chat(scenario_name):
    st.session_state.scenario_name = scenario_name
    st.session_state.messages = [
        {"role": "AI", "content": SCENARIOS[scenario_name]["opening"]}
    ]
    st.session_state.report = None


def render_header():
    st.markdown("""
    <style>
    .main-title {
        font-size: 44px;
        font-weight: 800;
        margin-bottom: 0;
    }
    .sub-title {
        font-size: 18px;
        color: #777;
        margin-top: 0;
    }
    .card {
        border: 1px solid rgba(120,120,120,0.25);
        border-radius: 18px;
        padding: 20px;
        background: rgba(255,255,255,0.03);
    }
    </style>
    """, unsafe_allow_html=True)
    st.markdown("<div class='main-title'>🤝 AI Negotiation Simulator Pro</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-title'>Practice salary, refund, rent, business, and project-defense negotiations with a realistic AI opponent.</div>", unsafe_allow_html=True)


# =============================
# APP
# =============================
render_header()

with st.sidebar:
    st.header("⚙️ Control Panel")
    scenario_name = st.selectbox("Choose scenario", list(SCENARIOS.keys()))
    scenario = SCENARIOS[scenario_name]
    st.write(f"{scenario['icon']} **AI role:** {scenario['ai_role']}")
    st.write(f"🎯 **Your goal:** {scenario['goal']}")
    st.write(f"🔥 **Difficulty:** {scenario['difficulty']}")

    if st.button("🔄 Start / Restart", use_container_width=True):
        reset_chat(scenario_name)

    st.divider()
    st.caption("Real AI mode requires Ollama running locally:")
    st.code("ollama pull llama3.2", language="bash")

if "messages" not in st.session_state or st.session_state.get("scenario_name") != scenario_name:
    reset_chat(scenario_name)

tab_chat, tab_history, tab_project = st.tabs(["💬 Negotiation Room", "📊 Reports", "🎓 Project Explanation"])

with tab_chat:
    left, right = st.columns([2.2, 1])

    with left:
        st.subheader(f"{scenario['icon']} {scenario_name}")
        st.info(f"Your goal: {scenario['goal']}")

        chat_area = st.container(border=True)
        with chat_area:
            for msg in st.session_state.messages:
                avatar = "🤖" if msg["role"] == "AI" else "🧑"
                with st.chat_message("assistant" if msg["role"] == "AI" else "user", avatar=avatar):
                    st.write(msg["content"])

        user_text = st.chat_input("Type your negotiation response...")
        if user_text:
            st.session_state.messages.append({"role": "User", "content": user_text})
            with st.spinner("AI opponent is thinking..."):
                reply = ai_reply(scenario_name, st.session_state.messages)
            st.session_state.messages.append({"role": "AI", "content": reply})
            st.rerun()

    with right:
        st.subheader("🧠 Winning Strategy")
        st.markdown("""
        **Use this structure:**
        1. Acknowledge the other side  
        2. State your goal clearly  
        3. Give evidence  
        4. Explain mutual benefit  
        5. Ask for a specific result  
        """)

        st.subheader("💬 Strong example")
        examples = {
            "Salary Negotiation": "I understand the budget concern, but based on my AI project experience and Python skills, I believe $1400 is fair because I can create value quickly for the team.",
            "Refund Negotiation": "I understand your policy, but the service failed to deliver what was promised. A refund would be fair and would help maintain customer trust.",
            "Rent Negotiation": "I respect your price, but if you reduce the rent slightly, I can commit to a longer lease and stable monthly payment.",
            "Business Deal Negotiation": "I understand the budget limitation. If we adjust the price, I can offer faster delivery and long-term cooperation.",
            "Project Defense Negotiation": "I understand the grading standard. My project deserves a high score because it combines role-based AI, prompt engineering, scoring, and real-world communication training."
        }
        st.success(examples[scenario_name])

        if st.button("🏁 Finish & Generate Score", use_container_width=True):
            user_messages = [m["content"] for m in st.session_state.messages if m["role"] == "User"]
            with st.spinner("Negotiation coach is evaluating..."):
                st.session_state.report = ai_score(scenario_name, user_messages)

        if st.session_state.report:
            report = st.session_state.report
            st.divider()
            st.subheader("📈 Performance Score")
            st.metric("Final Score", f"{report['final_score']}/10", report["level"])

            chart_df = pd.DataFrame({
                "Skill": ["Confidence", "Logic", "Persuasion", "Empathy"],
                "Score": [report["confidence"], report["logic"], report["persuasion"], report["empathy"]]
            })
            st.bar_chart(chart_df.set_index("Skill"))

            c1, c2 = st.columns(2)
            c1.metric("Confidence", f"{report['confidence']}/10")
            c2.metric("Logic", f"{report['logic']}/10")
            c1.metric("Persuasion", f"{report['persuasion']}/10")
            c2.metric("Empathy", f"{report['empathy']}/10")

            st.write("**Strengths**")
            for s in report["strengths"]:
                st.write(f"✅ {s}")

            st.write("**Weaknesses**")
            for w in report["weaknesses"]:
                st.write(f"⚠️ {w}")

            st.write("**Advice**")
            st.write(report["advice"])

            if st.button("💾 Save Report", use_container_width=True):
                history = load_history()
                history.append({
                    "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
                    "scenario": scenario_name,
                    "messages": st.session_state.messages,
                    "report": report
                })
                save_history(history)
                st.success("Saved.")

with tab_history:
    st.subheader("📊 Saved Negotiation Reports")
    history = load_history()
    if not history:
        st.warning("No saved reports yet. Finish a negotiation and click Save Report.")
    else:
        rows = []
        for item in history:
            r = item["report"]
            rows.append({
                "Date": item["date"],
                "Scenario": item["scenario"],
                "Final": r["final_score"],
                "Confidence": r["confidence"],
                "Logic": r["logic"],
                "Persuasion": r["persuasion"],
                "Empathy": r["empathy"],
                "Level": r["level"]
            })
        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True)
        st.line_chart(df.set_index("Date")[["Final", "Confidence", "Logic", "Persuasion", "Empathy"]])

        if st.button("Clear saved history"):
            save_history([])
            st.success("History cleared.")
            st.rerun()

with tab_project:
    st.subheader("🎓 Explanation for Final Project Defense")
    st.markdown("""
    ## Project Name
    **AI Negotiation Simulator Pro**

    ## Problem
    Many students have technical knowledge but lack confidence in real-life negotiation situations such as salary offers, refunds, rent, business deals, or project defense.

    ## Solution
    This project creates a safe AI simulation environment. The user chooses a negotiation scenario, talks with an AI opponent, and receives a performance report.

    ## AI / Prompt Engineering
    The project uses:
    - role-based prompting
    - scenario-specific prompts
    - multi-turn AI conversation
    - strict evaluation prompt
    - structured JSON scoring
    - local LLM with Ollama / Llama 3.2

    ## Why It Is Not a Simple Chatbot
    A simple chatbot only answers questions. This project simulates goal-based negotiation, gives realistic resistance, evaluates the user, and provides improvement advice.

    ## Scoring Criteria
    The system evaluates:
    - Confidence
    - Logic
    - Persuasion
    - Empathy

    ## Future Improvements
    - Voice input
    - User login
    - More scenarios
    - Progress tracking over time
    - Multilingual negotiation training
    """)
