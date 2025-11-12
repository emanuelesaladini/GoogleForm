"""
google_form_filler.py

A minimal module to fill a Google Form with AI-generated answers.

Features
--------
- Loads API key from .env automatically (python-dotenv).
- Uses AsyncOpenAI and asyncio.gather to query all questions concurrently.
- Works with common Google Forms widgets:
  * Short/long text (contenteditable textboxes)
  * Multiple choice (single select)
  * Checkboxes (multi select, returned as JSON array)
  * Dropdowns (custom listbox)
- Lets a user provide a general "style/persona" in the terminal.

Usage (example from a Python REPL or another script)
----------------------------------------------------
from google_form_filler import fill_google_form_interactive

# Replace with your live form URL:
url = "https://docs.google.com/forms/d/e/XXXXXXXXXXXX/viewform"

# This will prompt you for the "style" in the terminal
fill_google_form_interactive(url, headless=True, auto_submit=False)

Notes
-----
- This does NOT auto-submit by default (set auto_submit=True to submit).
- Captchas, SSO-gated forms, file-upload items, and highly customized forms
  may not be supported.
- Google Forms UI can change; selectors below are chosen to be as robust as possible
  but may need adjustments for atypical forms.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from openai import AsyncOpenAI

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.remote.webelement import WebElement
from selenium.webdriver.chrome.options import Options as ChromeOptions
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import (
    TimeoutException,
    NoSuchElementException,
    ElementClickInterceptedException,
    StaleElementReferenceException,
)

url = "https://docs.google.com/forms/d/e/1FAIpQLSeKl1y5f0EGClMBQt8_wdnfcyBJtAXPFperuYsWm9U_D4OHNQ/viewform?usp=header"

# If Selenium can't locate a suitable driver automatically in your environment,
# uncomment the following lines and ensure `webdriver-manager` is installed.
# from selenium.webdriver.chrome.service import Service as ChromeService
# from webdriver_manager.chrome import ChromeDriverManager


# ---------------------------
# Data modeling
# ---------------------------

@dataclass
class FormQuestion:
    index: int
    container: WebElement  # The outer "listitem" container for the question
    qtype: str             # 'text' | 'paragraph' | 'radio' | 'checkboxes' | 'dropdown'
    prompt: str
    # For option-based types:
    option_texts: List[str] = field(default_factory=list)
    option_elements: List[WebElement] = field(default_factory=list)
    # For text types:
    input_element: Optional[WebElement] = None


# ---------------------------
# Utilities
# ---------------------------

def _normalize(s: str) -> str:
    """Normalize text for tolerant matching."""
    return re.sub(r"\s+", " ", (s or "").strip()).lower()


def _clear_and_type(el: WebElement, text: str) -> None:
    """
    Clear a Google-Forms contenteditable textbox (or input/textarea) and type text.
    """
    try:
        el.click()
    except ElementClickInterceptedException:
        pass

    try:
        # Works for most contenteditable divs:
        el.send_keys(Keys.CONTROL, "a")
        el.send_keys(Keys.BACK_SPACE)
    except Exception:
        pass

    el.send_keys(text)


def _first_or_none(elems: List[WebElement]) -> Optional[WebElement]:
    return elems[0] if elems else None


def _visible_text(el: WebElement) -> str:
    """Safe text getter that tolerates dynamic DOM."""
    try:
        return el.text.strip()
    except StaleElementReferenceException:
        return ""


def _get_question_prompt(container: WebElement) -> str:
    """
    Try multiple strategies to find the question prompt within a listitem container.
    """
    # 1) role="heading" is common
    heads = container.find_elements(By.CSS_SELECTOR, "[role='heading']")
    for h in heads:
        t = _visible_text(h)
        if t:
            return t

    # 2) aria-label on container or descendants
    labelish = container.get_attribute("aria-label")
    if labelish:
        return labelish.strip()

    descendants = container.find_elements(By.CSS_SELECTOR, "*[aria-label]")
    for d in descendants:
        val = d.get_attribute("aria-label")
        if val and len(val.strip()) > 0 and _normalize(val) not in {"your answer"}:
            return val.strip()

    # 3) Fall back to container text
    return _visible_text(container)


# ---------------------------
# Selenium: discovery
# ---------------------------

def _detect_question_type(container: WebElement) -> Tuple[str, Optional[WebElement], List[WebElement]]:
    """
    Returns (qtype, primary_input, option_elements)
    qtype in: 'text', 'paragraph', 'radio', 'checkboxes', 'dropdown'
    """
    # Text-like: contenteditable divs:
    textboxes = container.find_elements(By.CSS_SELECTOR, "div[role='textbox']")
    if textboxes:
        # Try to distinguish 'text' vs 'paragraph' by textbox size/aria-multiline
        tb = textboxes[0]
        multiline = tb.get_attribute("aria-multiline")
        return ("paragraph" if multiline == "true" else "text", tb, [])

    # Traditional inputs/textarea (rare on modern Google Forms)
    inputs = container.find_elements(By.CSS_SELECTOR, "input[type='text'], textarea")
    if inputs:
        tag = inputs[0].tag_name.lower()
        return ("paragraph" if tag == "textarea" else "text", inputs[0], [])

    # Radio (single choice)
    radios = container.find_elements(By.CSS_SELECTOR, "div[role='radio']")
    if radios:
        return ("radio", None, radios)

    # Checkboxes (multi choice)
    checkboxes = container.find_elements(By.CSS_SELECTOR, "div[role='checkbox']")
    if checkboxes:
        return ("checkboxes", None, checkboxes)

    # Dropdown (custom listbox)
    listboxes = container.find_elements(By.CSS_SELECTOR, "div[role='listbox']")
    if listboxes:
        return ("dropdown", listboxes[0], [])

    # Fallback: treat as text
    return ("text", _first_or_none(textboxes or inputs), [])


def _extract_option_texts(option_elements: List[WebElement]) -> List[str]:
    texts: List[str] = []
    for el in option_elements:
        label = el.get_attribute("aria-label")
        if label and label.strip():
            texts.append(label.strip())
        else:
            t = _visible_text(el)
            texts.append(t)
    # Deduplicate while preserving order
    seen = set()
    out = []
    for t in texts:
        key = _normalize(t)
        if key not in seen and t:
            seen.add(key)
            out.append(t)
    return out


def discover_questions(driver: webdriver.Chrome, wait_seconds: int = 12) -> List[FormQuestion]:
    """
    Scan the form for question containers, determine type + prompt + options.
    """
    wait = WebDriverWait(driver, wait_seconds)
    # Wait for any list-items to load
    wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, "div[role='listitem']")))

    containers = driver.find_elements(By.CSS_SELECTOR, "div[role='listitem']")
    questions: List[FormQuestion] = []
    for idx, c in enumerate(containers):
        qtype, primary_input, option_elems = _detect_question_type(c)
        prompt = _get_question_prompt(c)

        option_texts: List[str] = []
        if qtype in ("radio", "checkboxes"):
            option_texts = _extract_option_texts(option_elems)
        elif qtype == "dropdown":
            # We'll expand on demand later. For now, we try to peek any visible selected text.
            sel_text = _visible_text(primary_input) if primary_input else ""
            option_texts = [t for t in [sel_text] if t]

        questions.append(
            FormQuestion(
                index=idx,
                container=c,
                qtype=qtype,
                prompt=prompt or f"Question {idx+1}",
                option_texts=option_texts,
                option_elements=option_elems,
                input_element=primary_input,
            )
        )
    return questions


# ---------------------------
# OpenAI: concurrent answering
# ---------------------------

def _load_openai_client() -> AsyncOpenAI:
    load_dotenv()
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError(
            "OPENAI_API_KEY not found. Create a .env file with OPENAI_API_KEY=... "
            "or set it in your environment."
        )
    # Async client reads OPENAI_API_KEY from environment by default
    return AsyncOpenAI()


def _prompt_for_question(q: FormQuestion, style: str) -> str:
    """
    Build a tight instruction to yield parseable output.
    """
    base = (
        "You are filling out a Google Form on the user's behalf. "
        "Follow the user's general style guidance. Be plausible and concise."
    )
    style_line = f"General guidance from user: {style or 'Answer succinctly and helpfully.'}"

    if q.qtype in ("text", "paragraph"):
        return (
            f"{base}\n{style_line}\n\n"
            f"Question:\n{q.prompt}\n\n"
            "Respond with plain text only, no quotation marks or extra commentary. "
            "Prefer one sentence unless the question explicitly asks for more."
        )

    if q.qtype in ("radio", "dropdown"):
        opt_lines = "\n".join(f"- {o}" for o in q.option_texts) if q.option_texts else "(Options will be shown in the UI.)"
        return (
            f"{base}\n{style_line}\n\n"
            f"Question (single choice):\n{q.prompt}\n\n"
            f"Options:\n{opt_lines}\n\n"
            "Return EXACTLY one option string that best answers the question. "
            "Output ONLY the option text, copied verbatim from the list if present."
        )

    if q.qtype == "checkboxes":
        opt_lines = "\n".join(f"- {o}" for o in q.option_texts)
        return (
            f"{base}\n{style_line}\n\n"
            f"Question (multi-select checkboxes):\n{q.prompt}\n\n"
            f"Options:\n{opt_lines}\n\n"
            "Return your selected options as a JSON array of strings (e.g., [\"A\",\"C\"]). "
            "Return ONLY valid JSON, no commentary."
        )

    # Default
    return (
        f"{base}\n{style_line}\n\n"
        f"Question:\n{q.prompt}\n\n"
        "Respond with plain text only."
    )


async def _answer_one(client: AsyncOpenAI, q: FormQuestion, style: str, temperature: float = 0.6) -> Any:
    """
    Query ChatGPT for a single question. Output is:
      - str for 'text'/'paragraph'/'radio'/'dropdown'
      - list[str] for 'checkboxes'
    """
    prompt = _prompt_for_question(q, style)
    resp = await client.responses.create(
        model="gpt-5-chat-latest",
        input=prompt,
        temperature=temperature,
        max_output_tokens=300,
        instructions="You answer Google Form questions succinctly and only return the requested format."
    )
    raw = (resp.output_text or "").strip()

    if q.qtype == "checkboxes":
        # Expect a JSON array; be tolerant
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                # Convert all to strings
                return [str(x).strip() for x in parsed if str(x).strip()]
        except json.JSONDecodeError:
            # try to split by commas as a last resort
            parts = [p.strip() for p in re.split(r"[,\n]+", raw) if p.strip()]
            return parts
        return []

    # Everything else returns plain text
    return raw


async def generate_answers_concurrently(questions: List[FormQuestion], style: str, concurrency: int = 8) -> Dict[int, Any]:
    """
    Generate answers for all questions concurrently with a semaphore to avoid flooding.
    Returns mapping: question.index -> answer
    """
    client = _load_openai_client()
    sem = asyncio.Semaphore(concurrency)
    results: Dict[int, Any] = {}

    async def _wrapped(q: FormQuestion):
        async with sem:
            ans = await _answer_one(client, q, style)
            results[q.index] = ans

    await asyncio.gather(*[_wrapped(q) for q in questions])
    return results


# ---------------------------
# Selenium: applying answers
# ---------------------------

def _click_matching_option(option_elements: List[WebElement], target_text: str) -> bool:
    """
    Try to click the option whose visible or aria-label text matches target_text (fuzzy).
    """
    if not target_text:
        return False
    norm_target = _normalize(target_text)

    # Try exact/fuzzy match over aria-label first
    for el in option_elements:
        label = (el.get_attribute("aria-label") or "").strip()
        if _normalize(label) == norm_target:
            el.click()
            return True

    # Try visible text match
    for el in option_elements:
        txt = _visible_text(el)
        if _normalize(txt) == norm_target:
            el.click()
            return True

    # As last resort, choose by containment
    for el in option_elements:
        combined = _normalize((el.get_attribute("aria-label") or "") + " " + _visible_text(el))
        if norm_target and norm_target in combined:
            el.click()
            return True

    return False


def _open_dropdown_and_choose(driver: webdriver.Chrome, listbox_el: WebElement, choice_text: str) -> bool:
    """
    Google Forms dropdowns are custom listboxes. Click to open, then click an option by text.
    """
    try:
        listbox_el.click()
    except ElementClickInterceptedException:
        driver.execute_script("arguments[0].click();", listbox_el)

    # Options appear as role="option" in the popup menu
    WebDriverWait(driver, 8).until(
        EC.presence_of_element_located((By.CSS_SELECTOR, "div[role='option']"))
    )
    options = driver.find_elements(By.CSS_SELECTOR, "div[role='option']")
    norm_target = _normalize(choice_text)

    # Prefer exact matches
    for op in options:
        if _normalize(_visible_text(op)) == norm_target:
            op.click()
            return True

    # Fallback to containment
    for op in options:
        if norm_target in _normalize(_visible_text(op)):
            op.click()
            return True

    # If not found, close the menu (press ESC)
    listbox_el.send_keys(Keys.ESCAPE)
    return False


def apply_answers(driver: webdriver.Chrome, questions: List[FormQuestion], answers: Dict[int, Any]) -> None:
    """
    Applies answers to the form UI.
    """
    for q in questions:
        ans = answers.get(q.index, None)
        if ans is None:
            continue

        if q.qtype in ("text", "paragraph"):
            target = q.input_element or _first_or_none(q.container.find_elements(By.CSS_SELECTOR, "div[role='textbox'], input[type='text'], textarea"))
            if not target:
                continue
            _clear_and_type(target, str(ans))

        elif q.qtype == "radio":
            if isinstance(ans, str) and q.option_elements:
                clicked = _click_matching_option(q.option_elements, ans)
                if not clicked and q.option_elements:
                    # Fallback: choose the first
                    q.option_elements[0].click()

        elif q.qtype == "checkboxes":
            if not isinstance(ans, list):
                # tolerate comma-separated string
                if isinstance(ans, str):
                    ans = [a.strip() for a in ans.split(",") if a.strip()]
                else:
                    ans = []
            target_texts = [a for a in ans if a]
            for t in target_texts:
                _click_matching_option(q.option_elements, t)

        elif q.qtype == "dropdown":
            choice = str(ans) if not isinstance(ans, list) else (ans[0] if ans else "")
            if not choice:
                continue
            lb = q.input_element or _first_or_none(q.container.find_elements(By.CSS_SELECTOR, "div[role='listbox']"))
            if not lb:
                continue
            ok = _open_dropdown_and_choose(driver, lb, choice)
            if not ok:
                # Nothing matched; do nothing
                pass

        # else: ignore unknown types for now


# ---------------------------
# Public entry points (non-executable)
# ---------------------------

def fill_google_form(
    form_url: str,
    style: Optional[str] = None,
    *,
    headless: bool = True,
    wait_seconds: int = 15,
    auto_submit: bool = False,
    openai_concurrency: int = 8,
) -> None:
    """
    Open the given Google Form URL, discover questions, concurrently obtain answers from ChatGPT,
    and fill the form. If auto_submit=True, will click the "Submit" button at the end.

    This function performs terminal I/O (input) only if style is None.
    """
    # Prepare browser
    options = ChromeOptions()
    if headless:
        options.add_argument("--headless=new")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")

    # If Selenium can't resolve a driver in your environment, use webdriver-manager:
    # service = ChromeService(ChromeDriverManager().install())
    # driver = webdriver.Chrome(service=service, options=options)
    driver = webdriver.Chrome(options=options)  # Uses Selenium Manager in Selenium 4.10+

    try:
        driver.get(form_url)
        wait = WebDriverWait(driver, wait_seconds)
        wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, "form")))

        questions = discover_questions(driver, wait_seconds=wait_seconds)

        # Get the "style" / persona
        if style is None:
            try:
                style = input(
                    "Describe how the bot should respond (tone, persona, constraints). "
                    "Press Enter for a default, concise helpful style:\n> "
                ).strip()
            except EOFError:
                style = ""
        style = style or "Be concise, friendly, and realistic. Do not over-explain."

        # Generate answers concurrently
        try:
            answers = asyncio.run(
                generate_answers_concurrently(questions, style, concurrency=openai_concurrency)
            )
        except RuntimeError:
            # In case we're already inside an event loop (e.g., notebooks), fall back
            loop = asyncio.get_event_loop()
            answers = loop.run_until_complete(
                generate_answers_concurrently(questions, style, concurrency=openai_concurrency)
            )

        # Apply answers to the browser
        apply_answers(driver, questions, answers)

        # Optionally submit
        if auto_submit:
            # Try to click a button with "Submit" text
            submit_buttons = driver.find_elements(By.XPATH, "//span[normalize-space()='Submit']/ancestor::div[@role='button']")
            if not submit_buttons:
                # Alternate: button[role=button] with aria-label containing Submit
                submit_buttons = driver.find_elements(By.CSS_SELECTOR, "div[role='button'][aria-label*='Submit']")
            if submit_buttons:
                try:
                    submit_buttons[0].click()
                except ElementClickInterceptedException:
                    driver.execute_script("arguments[0].click();", submit_buttons[0])

    finally:
        # Keep the browser open briefly if headless=False so a human can review
        if not headless:
            try:
                input("Press Enter to close the browser...")
            except EOFError:
                pass
        driver.quit()


def fill_google_form_interactive(
    form_url: str,
    *,
    headless: bool = True,
    wait_seconds: int = 15,
    auto_submit: bool = False,
    openai_concurrency: int = 8,
) -> None:
    """
    Convenience wrapper identical to fill_google_form(), kept for readability.
    """
    fill_google_form(
        form_url=form_url,
        style=None,  # will prompt the user in terminal
        headless=headless,
        wait_seconds=wait_seconds,
        auto_submit=auto_submit,
        openai_concurrency=openai_concurrency,
    )

