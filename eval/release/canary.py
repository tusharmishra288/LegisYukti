"""
Stage 4 - post-deploy canary / synthetic monitoring. Asks the LIVE app real questions
in a real browser and checks the answers deterministically. Standalone (stdlib +
playwright) so the keep-alive workflow can run it without installing the app.

    SPACE_URL=https://<space>.hf.space python eval/release/canary.py            # 1 question
    SPACE_URL=https://<space>.hf.space python eval/release/canary.py --all      # 3 questions (after deploy)

Uses its own workspace (?checkpoint=ZZ-CANARY), hidden from the visitor workspace list.
Exit 1 if any check fails (the workflow then opens an issue).
"""
import argparse
import os
import re
import sys
import time

CHECKS = [  # question, a section the answer must cite, max seconds
    ("What is the punishment for theft under the new criminal law?", r"\b303\b", 180),
    ("My cheque bounced. What legal action can be taken against me?", r"\b138\b", 180),
    ("Which fundamental right protects personal liberty?", r"\b21\b", 180),
]


def ask(page, question, pattern, budget):
    before = page.inner_text("body").count("Disclaimer")
    box = page.locator('[data-testid="stChatInputTextArea"], [data-testid="stChatInput"] textarea').first
    box.fill(question)
    box.press("Enter")
    t0 = time.time()
    while time.time() - t0 < budget:
        page.wait_for_timeout(3000)
        if page.inner_text("body").count("Disclaimer") > before:
            break
    took = time.time() - t0
    last = page.locator('[data-testid="stChatMessage"]').last.inner_text()
    problems = []
    if took >= budget:
        problems.append(f"no answer within {budget}s")
    if "Disclaimer" not in last:
        problems.append("no disclaimer")
    if not re.search(pattern, last):
        problems.append(f"expected citation {pattern} missing")
    if page.locator('[data-testid="stException"]').count():
        problems.append("app rendered an exception")
    return took, problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    from playwright.sync_api import sync_playwright

    url = os.environ["SPACE_URL"].rstrip("/") + "/?checkpoint=ZZ-CANARY"
    failed = False
    with sync_playwright() as p:
        try:
            browser = p.chromium.launch(channel="chrome")
        except Exception:
            browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1366, "height": 900})
        page.goto(url, wait_until="domcontentloaded", timeout=120_000)
        page.wait_for_selector('[data-testid="stChatInput"]', timeout=600_000)
        for q, pattern, budget in (CHECKS if a.all else CHECKS[:1]):
            took, problems = ask(page, q, pattern, budget)
            status = "OK  " if not problems else "FAIL"
            failed |= bool(problems)
            print(f"{status} {took:5.0f}s  {q[:60]}  {'; '.join(problems)}")
        page.screenshot(path="canary.png", full_page=True)
        browser.close()
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
