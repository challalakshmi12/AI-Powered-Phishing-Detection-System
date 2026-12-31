# detector.py
# Rule-based, fully explainable phishing checker for URLs and emails.
# Every red flag adds points. Risk score = sum of points (maximum 100).
# This is NOT a trained probability. The dashboard says so on screen.

import re
from urllib.parse import urlparse

BRANDS = {
    "paypal": "paypal.com", "amazon": "amazon.com", "google": "google.com",
    "microsoft": "microsoft.com", "apple": "apple.com", "facebook": "facebook.com",
    "instagram": "instagram.com", "netflix": "netflix.com", "whatsapp": "whatsapp.com",
    "linkedin": "linkedin.com", "dropbox": "dropbox.com", "ebay": "ebay.com",
    "paytm": "paytm.com", "flipkart": "flipkart.com", "hdfc": "hdfcbank.com",
    "icici": "icicibank.com", "sbi": "sbi.co.in", "dhl": "dhl.com", "fedex": "fedex.com",
    "outlook": "outlook.com", "office365": "office.com", "chase": "chase.com",
}
TRUSTED = {
    "google.com", "github.com", "wikipedia.org", "microsoft.com", "apple.com", "amazon.com",
    "amazon.in", "python.org", "stackoverflow.com", "linkedin.com", "youtube.com",
    "facebook.com", "instagram.com", "paypal.com", "netflix.com", "whatsapp.com",
    "dropbox.com", "ebay.com", "flipkart.com", "paytm.com", "sbi.co.in", "hdfcbank.com",
    "icicibank.com", "office.com", "outlook.com", "live.com", "yahoo.com", "bing.com",
    "mozilla.org", "kaggle.com", "anthropic.com", "claude.ai", "uci.edu", "nih.gov",
}
SHORTENERS = {"bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "cutt.ly", "rb.gy", "shorturl.at"}
FREE_HOSTS = ("firebaseapp.com", "web.app", "weebly.com", "wixsite.com", "blogspot.com",
              "github.io", "ipfs.io", "netlify.app", "pages.dev", "workers.dev", "herokuapp.com",
              "000webhostapp.com", "glitch.me", "vercel.app", "godaddysites.com")
RISKY_TLDS = {"xyz", "top", "tk", "ml", "ga", "cf", "gq", "click", "work", "support", "zip",
              "icu", "buzz", "rest", "cyou", "monster", "country"}
URL_WORDS = ["login", "signin", "verify", "secure", "account", "update", "confirm", "password",
             "webscr", "wallet", "support", "invoice", "billing", "auth", "helpdesk", "recover"]
SECOND_LEVEL = {"co", "com", "org", "net", "gov", "ac", "edu"}


def registered_domain(host):
    parts = host.split(".")
    if len(parts) >= 3 and parts[-2] in SECOND_LEVEL and len(parts[-1]) == 2:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:]) if len(parts) >= 2 else host


def normalize_leet(text):
    return text.translate(str.maketrans("013458@", "oleasba"))


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def level(score):
    if score >= 55:
        return "HIGH RISK"
    if score >= 25:
        return "MEDIUM RISK"
    return "LOW RISK"


def analyze_url(url):
    """Returns (score, flags). flags = list of (points, plain-English reason)."""
    url = url.strip()
    raw = url if "://" in url else "http://" + url
    p = urlparse(raw)
    host = (p.hostname or "").lower()
    path = (p.path or "") + (("?" + p.query) if p.query else "")
    full = (host + path).lower()
    reg = registered_domain(host)
    name = reg.split(".")[0]
    flags = []

    def add(points, text):
        flags.append((points, text))

    if not host:
        return 0, [(0, "Could not read a web address from this text.")]

    trusted = reg in TRUSTED
    if trusted:
        add(-30, "The main domain (%s) belongs to a well-known site." % reg)

    if re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}", host):
        add(40, "The address uses a raw IP number instead of a website name.")
    if "@" in url:
        add(25, "The URL contains '@', which can hide the real destination.")
    if host.startswith("xn--") or ".xn--" in host:
        add(25, "The domain uses look-alike (punycode) characters.")
    if p.scheme == "http":
        add(10, "The connection is not encrypted (http, not https).")
    if p.port not in (None, 80, 443):
        add(10, "It uses an unusual port number (%s)." % p.port)

    # Brand impersonation: brand name appears but the real domain is not the brand's
    host_clean = normalize_leet(host)
    for brand, real in BRANDS.items():
        if reg == real or reg.endswith("." + real):
            continue
        if brand in host_clean:
            swapped = brand not in host
            if swapped:
                add(40, "The domain imitates '%s' by swapping characters (looks like %s)." % (brand, real))
            else:
                add(35, "The domain uses the name '%s' but the real domain is %s, not %s." % (brand, real, reg))
            break
        for token in re.split(r"[-.]", normalize_leet(name)):
            if len(token) >= 5 and token != brand and edit_distance(token, brand) == 1:
                add(35, "The name '%s' is one letter away from '%s'." % (token, brand))
                break

    # brand only in the path of an unrelated domain
    if not trusted and not any(f[1].startswith(("The domain uses the name", "The domain imitates")) for f in flags):
        for brand in BRANDS:
            if brand in path.lower():
                add(15, "The path mentions '%s' on a domain that is not %s." % (brand, BRANDS[brand]))
                break

    if reg in SHORTENERS:
        add(20, "This is a link-shortener, so the real destination is hidden.")
    if any(host == h or host.endswith("." + h) for h in FREE_HOSTS):
        add(18, "It is hosted on a free hosting service that attackers often use.")
    if reg.split(".")[-1] in RISKY_TLDS:
        add(15, "The ending '.%s' is often used by throwaway phishing domains." % reg.split(".")[-1])
    if name.count("-") >= 2:
        add(12, "The domain name has several hyphens.")
    if len(host.split(".")) - len(reg.split(".")) >= 3:
        add(12, "It has many sub-domains, which can hide the real site.")
    if sum(c.isdigit() for c in name) >= 4:
        add(8, "The domain name contains many digits.")

    words = [w for w in URL_WORDS if w in full]
    if words:
        add(16 if len(words) >= 2 else 8,
            "It contains sensitive words: %s." % ", ".join(words[:5]))
    if re.search(r"[a-z0-9]{25,}", full):
        add(10, "It contains a long random-looking string.")
    if len(url) > 120:
        add(12, "The URL is very long (%d characters)." % len(url))
    elif len(url) > 75:
        add(8, "The URL is long (%d characters)." % len(url))
    if "//" in path:
        add(8, "The path contains '//', a common redirect trick.")

    score = max(0, min(100, sum(f[0] for f in flags)))
    if not flags or all(f[0] < 0 for f in flags):
        flags.append((0, "No red flags were found in the address text."))
    return score, flags


URGENT = ["urgent", "immediately", "within 24 hours", "within 48 hours", "act now", "final notice",
          "last warning", "expires today", "limited time", "as soon as possible", "right away"]
THREATS = ["suspended", "locked", "will be closed", "unauthorized", "unusual activity",
           "security alert", "unusual sign-in", "deactivated", "legal action", "blocked"]
CREDENTIALS = ["verify your account", "confirm your password", "update your payment", "enter your otp",
               "your password", "credit card", "card number", "cvv", "bank details", "social security",
               "login to", "log in to", "sign in to", "confirm your identity", "verify your identity"]
GREETING = ["dear customer", "dear user", "dear sir/madam", "dear account holder", "dear member", "dear client"]
PRIZE = ["you have won", "lottery", "claim your prize", "congratulations", "free gift", "refund of", "inheritance"]
RISKY_FILES = [".exe", ".scr", ".zip", "enable macros", "enable content"]


def analyze_email(text):
    low = text.lower()
    flags = []

    def count_hits(words, per, cap, message):
        hits = [w for w in words if w in low]
        if hits:
            flags.append((min(cap, per * len(hits)), "%s: %s." % (message, ", ".join('"%s"' % h for h in hits[:4]))))

    count_hits(URGENT, 8, 24, "It pressures you to act fast")
    count_hits(THREATS, 8, 24, "It threatens a problem with your account")
    count_hits(CREDENTIALS, 12, 30, "It asks for sensitive information or a login")
    count_hits(GREETING, 8, 8, "It uses a generic greeting instead of your name")
    count_hits(PRIZE, 10, 20, "It offers a prize, refund or reward")
    count_hits(RISKY_FILES, 10, 10, "It mentions risky file types")

    links = re.findall(r"(?:https?://|www\.)[^\s<>\"')\]]+", text, flags=re.I)
    links = [l.rstrip(".,;") for l in links]
    link_results = []
    for l in dict.fromkeys(links):
        s, f = analyze_url(l)
        link_results.append((l, s, f))
    if link_results:
        worst = max(link_results, key=lambda x: x[1])
        if worst[1] > 0:
            flags.append((round(worst[1] * 0.6),
                          "Its riskiest link (%s) scored %d out of 100." % (worst[0][:60], worst[1])))
    score = max(0, min(100, sum(f[0] for f in flags)))
    if not flags:
        flags.append((0, "No typical phishing wording or risky links were found."))
    return score, flags, link_results


def looks_like_url(text):
    t = text.strip()
    return (" " not in t) and ("\n" not in t) and ("." in t or "://" in t)