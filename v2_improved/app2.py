# app2.py  -  PhishGuard dashboard
# Paste a URL or an email -> risk score, the reasons behind it, and what to do next.
# Run from inside v2_improved with:  streamlit run app2.py

import html
import streamlit as st
from detector import analyze_url, analyze_email, looks_like_url, level

st.set_page_config(page_title="PhishGuard", page_icon="🛡️", layout="wide")

# ------------------------------------------------------------------ styling
st.markdown("""
<style>
.hero {background: linear-gradient(120deg,#0f2027,#203a43,#2c5364); padding: 28px 34px;
       border-radius: 18px; color: white; margin-bottom: 18px;}
.hero h1 {margin: 0; font-size: 2.2rem;}
.hero p {margin: 6px 0 0 0; opacity: .85; font-size: 1.02rem;}
.ring {width: 190px; height: 190px; border-radius: 50%; display:flex; align-items:center;
       justify-content:center; margin: auto;}
.ring-inner {width: 142px; height: 142px; border-radius: 50%; background: #0e1117; display:flex;
       flex-direction:column; align-items:center; justify-content:center; color: white;}
.ring-inner .num {font-size: 2.6rem; font-weight: 800; line-height: 1;}
.ring-inner .sub {font-size: .8rem; opacity: .7;}
.verdict {padding: 20px 24px; border-radius: 16px; color: white;}
.verdict h2 {margin: 0; font-size: 1.9rem;}
.verdict p {margin: 8px 0 0 0; font-size: 1.02rem; opacity: .95;}
.card {border-radius: 14px; padding: 14px 18px; margin-bottom: 10px; background: #161b22;
       border-left: 6px solid #888;}
.card .pts {float: right; font-weight: 800; padding: 2px 12px; border-radius: 20px; font-size: .95rem;}
.card .why {margin-top: 6px; opacity: .92;}
.card .bar {height: 6px; border-radius: 4px; margin-top: 10px;}
.up   {border-left-color: #ff5a5f;} .up .pts   {background:#ff5a5f22; color:#ff7b80;} .up .bar {background:#ff5a5f;}
.down {border-left-color: #2ecc71;} .down .pts {background:#2ecc7122; color:#5be08f;} .down .bar {background:#2ecc71;}
.none {border-left-color: #6c7a89;} .none .pts {background:#6c7a8933; color:#aab4be;}
.step {display:flex; gap: 14px; background:#161b22; border-radius: 14px; padding: 14px 18px; margin-bottom: 10px;}
.step .n {min-width: 34px; height: 34px; border-radius: 50%; background:#2c5364; color:white;
          display:flex; align-items:center; justify-content:center; font-weight:800;}
.stack {display:flex; height: 20px; border-radius: 10px; overflow:hidden; margin: 6px 0 4px 0;}
.legend {font-size:.85rem; opacity:.85;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <h1>🛡️ PhishGuard</h1>
  <p>Paste a link or a whole email. Get a risk score, the exact reasons behind it, and what to do next.</p>
</div>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------ examples in the sidebar
EXAMPLES = {
    "Real site (GitHub link)": "https://github.com/torvalds/linux",
    "Fake Amazon link": "https://www.amaz0n-account-verify.top/ap/signin",
    "Fake PayPal link (IP address)": "http://192.168.44.12/paypal/login/verify.php",
    "Phishing email": ("Dear Customer,\n\nYour account has been suspended due to unusual activity. "
                       "Verify your account immediately: http://paypa1-secure-login.xyz/verify?id=88213 "
                       "or it will be closed within 24 hours.\n\nSecurity Team"),
    "Normal email": ("Hi Rahul, attaching the notes from today's class. See you on Monday. "
                     "Notes: https://github.com/rahul/notes"),
}


def load_example(key):
    st.session_state["inp"] = EXAMPLES[key]


st.sidebar.header("Try an example")
for k in EXAMPLES:
    st.sidebar.button(k, on_click=load_example, args=(k,), use_container_width=True)
st.sidebar.markdown("---")
st.sidebar.caption("The score is a transparent checklist total, not a learned probability. "
                   "A low score never proves something is safe.")

text = st.text_area("Paste a URL or an email", key="inp", height=170,
                    placeholder="https://example.com/login   or the full text of an email")
go = st.button("🔍 Check now", type="primary")


# ------------------------------------------------------------------ helper functions
def colors(verdict):
    return {"HIGH RISK": ("#e63946", "#a4161a"), "MEDIUM RISK": ("#f4a261", "#c76b1c"),
            "LOW RISK": ("#2ecc71", "#1b8a4a")}[verdict]


def next_steps(is_url, verdict, flag_text):
    steps = []
    if verdict == "HIGH RISK":
        steps.append(("Do not click, reply or open attachments",
                      "Treat this as phishing until proven otherwise. Close the page or leave the email unopened."))
        steps.append(("Never type a password, OTP, card number or PIN",
                      "Real companies do not ask for these through links or emails."))
    elif verdict == "MEDIUM RISK":
        steps.append(("Pause before you click",
                      "Some warning signs were found. Do not enter any personal information until you verify it."))
    else:
        steps.append(("No major red flags found, but stay alert",
                      "This only means no known tricks were detected in the text. It is not a guarantee."))
    if any(k in flag_text for k in ("imitates", "uses the name", "one letter away", "mentions '")):
        steps.append(("Go to the real site yourself",
                      "Type the company's official address in your browser or use its official app. Do not use the link."))
    if "link-shortener" in flag_text:
        steps.append(("Reveal where the short link goes",
                      "Use a link-expander (preview) tool before opening it, or ask the sender on another channel."))
    if not is_url and ("sensitive information" in flag_text or "pressures" in flag_text or "threatens" in flag_text):
        steps.append(("Contact the sender on a trusted channel",
                      "Call the number printed on your card or the company's official website to ask if the message is real."))
    if verdict != "LOW RISK":
        steps.append(("If you already clicked or entered details",
                      "Change that password now, turn on two-step verification, and tell your bank if card or "
                      "banking details were shared. Run an antivirus scan if you downloaded a file."))
        steps.append(("Report it",
                      "Use your email app's 'Report phishing' option. In India you can report at cybercrime.gov.in "
                      "or call the cyber-crime helpline 1930."))
    steps.append(("Make a habit of checking the address",
                  "Read the domain (the part just before the first single '/') letter by letter. "
                  "The real name must be the last part before .com, .in and so on."))
    return steps


# ------------------------------------------------------------------ run the check
if go and text.strip():
    is_url = looks_like_url(text)
    if is_url:
        score, flags = analyze_url(text)
        links = []
    else:
        score, flags, links = analyze_email(text)
    verdict = level(score)
    c_main, c_dark = colors(verdict)
    ups = sorted([f for f in flags if f[0] > 0], key=lambda f: -f[0])
    downs = [f for f in flags if f[0] < 0]
    neutral = [f for f in flags if f[0] == 0]

    # -------- headline row
    col_ring, col_verdict = st.columns([1, 2.2])
    with col_ring:
        st.markdown(
            '<div class="ring" style="background: conic-gradient(%s %d%%, #2b3139 0);">'
            '<div class="ring-inner"><div class="num">%d</div><div class="sub">out of 100</div></div></div>'
            % (c_main, score, score), unsafe_allow_html=True)
    with col_verdict:
        if ups:
            summary = ("We found %d warning sign%s. The biggest one: %s"
                       % (len(ups), "" if len(ups) == 1 else "s", html.escape(ups[0][1])))
        else:
            summary = "We found no warning signs in the text you pasted."
        st.markdown(
            '<div class="verdict" style="background: linear-gradient(120deg,%s,%s);">'
            '<h2>%s</h2><p>Detected input: <b>%s</b></p><p>%s</p></div>'
            % (c_main, c_dark, verdict, "web address (URL)" if is_url else "email", summary),
            unsafe_allow_html=True)

    # -------- where the score came from
    st.markdown("### 📊 Where the score comes from")
    total_up = sum(f[0] for f in ups) or 1
    palette = ["#e63946", "#f4a261", "#e9c46a", "#2a9d8f", "#457b9d", "#8d6cab", "#6c7a89", "#b5838d"]
    segs, legend = "", ""
    for i, (pts, why) in enumerate(ups):
        w = pts / total_up * 100
        segs += '<div style="width:%.1f%%;background:%s"></div>' % (w, palette[i % len(palette)])
        legend += '<span style="color:%s">■</span> +%d &nbsp; ' % (palette[i % len(palette)], pts)
    if ups:
        st.markdown('<div class="stack">%s</div><div class="legend">%s</div>' % (segs, legend),
                    unsafe_allow_html=True)
    st.caption("Risk score = points of all red flags, minus points for signs of a well-known site, "
               "limited to 0-100. Each point is explained below.")

    # -------- reasons
    st.markdown("### 🔎 Why it is considered %s" % ("risky" if verdict != "LOW RISK" else "low risk"))
    for pts, why in ups:
        st.markdown(
            '<div class="card up"><span class="pts">+%d</span><b>Red flag</b>'
            '<div class="why">%s</div><div class="bar" style="width:%d%%"></div></div>'
            % (pts, html.escape(why), min(100, pts * 2.2)), unsafe_allow_html=True)
    for pts, why in downs:
        st.markdown(
            '<div class="card down"><span class="pts">%d</span><b>Reassuring sign</b>'
            '<div class="why">%s</div></div>' % (pts, html.escape(why)), unsafe_allow_html=True)
    for pts, why in neutral:
        st.markdown('<div class="card none"><span class="pts">0</span><b>Note</b>'
                    '<div class="why">%s</div></div>' % html.escape(why), unsafe_allow_html=True)

    # -------- email links
    if links:
        st.markdown("### 🔗 Links found inside the email")
        for l, s, f in links:
            v = level(s)
            cm, _ = colors(v)
            st.markdown(
                '<div class="card" style="border-left-color:%s"><span class="pts" '
                'style="background:%s33;color:%s">%d / 100</span><b>%s</b>'
                '<div class="why">%s</div></div>'
                % (cm, cm, cm, s, v, html.escape(l[:90])), unsafe_allow_html=True)

    # -------- next steps
    st.markdown("### ✅ What to do next")
    flag_text = " ".join(f[1] for f in flags)
    for i, (title, body) in enumerate(next_steps(is_url, verdict, flag_text), 1):
        st.markdown('<div class="step"><div class="n">%d</div><div><b>%s</b><br>%s</div></div>'
                    % (i, html.escape(title), html.escape(body)), unsafe_allow_html=True)

    with st.expander("How reliable is this score?"):
        st.write(
            "- It is a **checklist**, so every number can be traced to a reason above. It was not learned from data.\n"
            "- Bands: 0-24 low, 25-54 medium, 55-100 high.\n"
            "- It reads only the text you paste. It does not open the website or verify the sender.\n"
            "- A brand-new phishing site with a clean-looking address can score low, and an unusual but "
            "legitimate link can score higher than it deserves.\n"
            "- Our trained machine-learning models (hybrid stacking, SHAP, LIME) are used in the research "
            "part of the project, on the dataset features."
        )
elif go:
    st.warning("Please paste a URL or an email first.")