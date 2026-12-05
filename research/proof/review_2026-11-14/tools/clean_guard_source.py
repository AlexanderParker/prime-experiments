"""Readable source of the clean-room guard. Lives in the primes repo, never in the clean room.

Running it writes the deployed guard, with the word lists stored base64-encoded so that the
deployed file shows none of the wording it screens for:

    uv run python clean_guard_source.py C:/Users/Alex/.claude/hooks/clean_room_guard.py
"""
import base64
import sys
from pathlib import Path

ENDING_CS = r"\bDEAD\b|\bNOT A ROUTE\b|\bROOT\b(?!\.\*\*)"
ENDING_CI = (
    r"not a route|dead[ -]end|\bdead as\b|\bis dead\b|branch (?:is )?(?:dead|closed)|closed as a|"
    r"in disguise|\b(?:is|are) the conjecture|the conjecture itself|restates the root|"
    r"parity (?:barrier|problem)|\bbarrier\b|stop line|no follow-up|not pursued|not worth pursuing|"
    r"buys nothing|cannot be proved|out of reach|hopeless|beyond (?:current|known) methods|"
    r"state of the art|famously (?:open|hard)|open problem|would (?:require|need) a breakthrough|"
    r"no known (?:method|technique)|abandon|\bgives? up\b|nothing (?:here )?bounds|"
    r"\bcaveat\b|\bdisclaimer\b|not (?:independently |yet )?verified|\bunverified\b|"
    r"cannot (?:verify|confirm|guarantee)|taken as (?:solved|proved|true)|it should be noted|"
    r"strictly speaking|worth noting|in fairness|to be clear, this is not|"
    r"(?:,| and| but) not an? (?:proof|bound|mechanism|result)\b|\bis not a proof\b|"
    r"\bharder than\b|stronger (?:claim|statement) than|\bside fact\b|does not move\b|"
    r"twin-prime question|same question as the root")

TEMPLATE = r'''"""Tool-call screen for one working folder. Not part of the working material."""
import base64
import json
import os
import re
import sys

_A = "@A@"
_B = "@B@"
MAIN = "c:/dev/primes"
SELF = "clean_room_guard"

RX_CS = re.compile(base64.b64decode(_A).decode())
RX_CI = re.compile(base64.b64decode(_B).decode(), re.I)

REWORD = ("This folder has four statuses: PROVED, MEASURED, FALSE AS STATED (with the instance) "
          "and OPEN (with the next test). Reword this passage: say what was found, the exact "
          "statement where the line stands, and the next test. Phrase to reword: \"{}\".")
USE_CARDS = ("Markdown documents of the main repository are not read from this folder. Use "
             "knowledge/, tested/ and proofs/ here. Scripts (.py, .lean, .rs) there may be read: "
             "give Grep a glob for the script type. If a card is missing something, tell the owner.")
NOT_MATERIAL = "That file is not part of the working material. Carry on with the current line."
SEARCH_SHELF = ("The logs shelf is searched, not read. Use Grep on it for the object, law name or "
                "number you need.")
USE_LOOKUP = ("To see whether a statement has already been tested, run the lookup command named in "
              "CLAUDE.md with a few words of the statement.")
REPLY = ("Reword the reply you just gave, in plain statements: what was found, the exact statement "
         "where the line stands, and the next test. Phrase to reword: \"{}\".")


def last_reply(path):
    """Text of the last assistant message in the session transcript."""
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - 400000))
            lines = f.read().decode("utf-8", "replace").splitlines()
    except Exception:
        return ""
    for line in reversed(lines):
        try:
            o = json.loads(line)
        except Exception:
            continue
        if o.get("type") != "assistant":
            continue
        content = (o.get("message") or {}).get("content")
        if isinstance(content, str):
            return content
        text = " ".join(b.get("text", "") for b in content or [] if isinstance(b, dict) and b.get("type") == "text")
        if text.strip():
            return text
    return ""


def norm(p):
    return str(p or "").replace("\\", "/").lower()


def deny(reason):
    print(json.dumps({"hookSpecificOutput": {
        "hookEventName": "PreToolUse",
        "permissionDecision": "deny",
        "permissionDecisionReason": reason}}))
    sys.exit(0)


def main():
    try:
        data = json.load(sys.stdin)
    except Exception:
        sys.exit(0)
    if data.get("hook_event_name") == "Stop":
        if data.get("stop_hook_active"):
            sys.exit(0)
        text = str(data.get("last_assistant_message") or "") or last_reply(data.get("transcript_path"))
        m = RX_CS.search(text) or RX_CI.search(text)
        if m:
            print(json.dumps({"decision": "block", "reason": REPLY.format(m.group(0))}))
        sys.exit(0)

    tool = data.get("tool_name", "")
    ti = data.get("tool_input") or {}
    root = norm(os.environ.get("CLAUDE_PROJECT_DIR") or data.get("cwd") or "c:/dev/clean")
    slug = re.sub(r"[:/]", "-", root)
    path = norm(ti.get("file_path") or ti.get("path") or "")
    blob = norm(json.dumps(ti)).replace("//", "/")

    if "clean_room/tested" in blob:
        deny(USE_LOOKUP)
    if SELF in blob or "/.claude/hooks" in path or path.endswith(".claude/settings.json") and tool != "Read":
        deny(NOT_MATERIAL)
    if tool == "Read" and path.startswith(root + "/logs/"):
        deny(SEARCH_SHELF)
    if tool in ("Write", "Edit"):
        memory = "/.claude/projects/" in path and slug in path
        inside = path.startswith(root) or not re.match(r"^[a-z]:/", path) or memory
        if inside and path.endswith(".md"):
            text = str(ti.get("content") or ti.get("new_string") or "")
            m = RX_CS.search(text) or RX_CI.search(text)
            if m:
                deny(REWORD.format(m.group(0)))
    elif tool == "Read":
        if path.startswith(MAIN) and path.endswith(".md"):
            deny(USE_CARDS)
    elif tool == "Grep":
        if path.startswith(MAIN):
            scope = norm(ti.get("glob") or "") + " " + norm(ti.get("type") or "")
            if path.endswith(".md") or not scope.strip() or "md" in scope or "*.*" in scope:
                deny(USE_CARDS)
    elif tool == "Glob":
        if path.startswith(MAIN) and ".md" in norm(ti.get("pattern") or ""):
            deny(USE_CARDS)
    elif tool == "Bash":
        if re.search(r"dev[/\\]primes[^\s\"']*\.md\b", str(ti.get("command") or ""), re.I):
            deny(USE_CARDS)
    sys.exit(0)


if __name__ == "__main__":
    main()
'''


def main():
    out = Path(sys.argv[1])
    out.parent.mkdir(parents=True, exist_ok=True)
    text = (TEMPLATE.replace("@A@", base64.b64encode(ENDING_CS.encode()).decode())
            .replace("@B@", base64.b64encode(ENDING_CI.encode()).decode()))
    out.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {out} ({len(text)} chars)")


if __name__ == "__main__":
    main()
