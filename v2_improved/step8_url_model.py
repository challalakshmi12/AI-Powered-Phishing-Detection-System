# step8_url_model.py
# Purpose: build URL-only features and a URL phishing model, and test for shortcuts.
# Label in this dataset: 0 = phishing, 1 = legitimate.
# We train two versions:
#   NAIVE      : keeps https / www information (shortcut features)
#   NORMALIZED : removes scheme and 'www.' before extracting features
# Only the URL text is used, no internet lookups.

import math
import re
import numpy as np
import pandas as pd
from urllib.parse import urlparse
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, recall_score

SEED = 42
WORDS = ["login", "signin", "verify", "secure", "account", "update", "bank", "confirm",
         "password", "paypal", "webscr", "wallet", "support", "invoice", "billing", "auth"]


def entropy(text):
    if not text:
        return 0.0
    counts = {c: text.count(c) for c in set(text)}
    n = len(text)
    return -sum(v / n * math.log2(v / n) for v in counts.values())


def parse_parts(url):
    url = str(url).strip()
    raw = url if "://" in url else "http://" + url
    p = urlparse(raw)
    host = (p.hostname or "").lower()
    return raw.lower(), host, p.path or "", p.query or "", p.port


def extract(url, naive):
    raw, host, path, query, port = parse_parts(url)
    host_n = host[4:] if host.startswith("www.") else host        # normalized host
    full_n = host_n + path + (("?" + query) if query else "")      # no scheme, no www
    use_host = host if naive else host_n
    use_full = raw if naive else full_n

    parts = host_n.split(".")
    f = {
        "url_length": len(use_full),
        "host_length": len(use_host),
        "path_length": len(path),
        "query_length": len(query),
        "host_dots": use_host.count("."),
        "num_subdomains": max(len(parts) - 2, 0),
        "host_hyphens": use_host.count("-"),
        "host_digits": sum(c.isdigit() for c in use_host),
        "url_digits": sum(c.isdigit() for c in use_full),
        "digit_ratio": sum(c.isdigit() for c in use_full) / max(len(use_full), 1),
        "has_at": int("@" in use_full),
        "is_ip_host": int(bool(re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}", host_n))),
        "has_port": int(port is not None),
        "tld_length": len(parts[-1]) if parts else 0,
        "path_segments": len([s for s in path.split("/") if s]),
        "num_params": query.count("&") + (1 if query else 0),
        "special_chars": sum(use_full.count(c) for c in "@?&=_%~"),
        "suspicious_words": sum(w in use_full for w in WORDS),
        "long_token": int(bool(re.search(r"[a-z0-9]{25,}", use_full))),
        "host_entropy": entropy(host_n),
        "url_entropy": entropy(use_full),
        "has_path": int(len(path) > 1),
    }
    if naive:
        f["starts_https"] = int(raw.startswith("https"))
        f["has_www"] = int(host.startswith("www."))
    return f


def build(urls, naive):
    return pd.DataFrame([extract(u, naive) for u in urls])


if __name__ == "__main__":
    df = pd.read_csv("data/phiusiil.csv", usecols=["URL", "label"]).drop_duplicates("URL")
    print("Rows after removing duplicate URLs:", len(df))

    # Another possible shortcut: does the URL have a path?
    has_path = df["URL"].map(lambda u: len(parse_parts(u)[2]) > 1)
    print("\nShare of URLs with a path, by label (0 = phishing):")
    print(has_path.groupby(df["label"]).mean().round(3).to_string())

    y = df["label"].values
    urls = np.array(df["URL"].astype(str).tolist(), dtype=object)
    u_tr, u_te, y_tr, y_te = train_test_split(urls, y, test_size=0.2, random_state=SEED, stratify=y)

    # Small hand-written sanity set (illustrative only, NOT a benchmark).
    # Expected: 1 = legitimate, 0 = phishing. The phishing ones are made-up examples.
    sanity = [
        ("https://github.com/torvalds/linux", 1),
        ("https://en.wikipedia.org/wiki/Phishing", 1),
        ("https://mail.google.com/mail/u/0/#inbox", 1),
        ("https://docs.python.org/3/library/urllib.parse.html", 1),
        ("https://stackoverflow.com/questions/11227809/why-is-processing-a-sorted-array-faster", 1),
        ("https://learn.microsoft.com/en-us/azure/", 1),
        ("http://192.168.44.12/paypal/login/verify.php", 0),
        ("https://secure-paypal-verify-account.example-login.xyz/update", 0),
        ("http://bit-bank-confirm.com/signin?session=8f3a9c1d2b", 0),
        ("https://www.amaz0n-account-verify.top/ap/signin", 0),
        ("https://microsoft365-login-helpdesk.web.app/", 0),
    ]
    s_urls = [s[0] for s in sanity]
    s_true = np.array([s[1] for s in sanity])

    table = pd.DataFrame({"URL": [u[:55] for u in s_urls], "Expected": ["legit" if t == 1 else "phish" for t in s_true]})

    for naive, name in [(True, "NAIVE"), (False, "NORMALIZED")]:
        print("\n" + "=" * 60)
        print("Version:", name)
        X_tr, X_te = build(u_tr, naive), build(u_te, naive)
        model = XGBClassifier(n_estimators=200, max_depth=6, n_jobs=-1)
        model.fit(X_tr, y_tr)
        pred = model.predict(X_te)
        print("Test accuracy        : %.2f %%" % (accuracy_score(y_te, pred) * 100))
        print("Phishing recall      : %.2f %%" % (recall_score(y_te, pred, pos_label=0) * 100))
        print("False alarm rate     : %.2f %%" % (np.mean(pred[y_te == 1] == 0) * 100))
        p_phish = model.predict_proba(build(s_urls, naive))[:, 0]
        table[name + "_P(phish)%"] = (p_phish * 100).round(1)
        right = ((p_phish >= 0.5).astype(int) == (1 - s_true)).sum()
        print("Sanity set correct   : %d / %d" % (right, len(sanity)))

    print("\nSanity set: probability of phishing (%)")
    print(table.to_string(index=False))