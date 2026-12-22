#!/usr/bin/env python3
"""GitHub Action helper du workflow projet Hermes <-> GitHub Issue <-> Coder.

- issues labeled hermes:go : cree un chat Coder (POST /api/v2/chats) avec le prompt
  porte par le dernier commentaire `<!-- hermes:coder-prompt -->`, apres avoir verifie
  que le poseur du label a les droits d'ecriture et qu'aucun autre chat hermes:in-dev
  n'est actif sur le depot.
- issue_comment : relaie le texte d'un commentaire humain au chat Coder actif de
  l'Issue (POST /api/v2/chats/{id}/messages).

Stdlib uniquement. Aucun secret n'est imprime.
"""
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request

GH_API = "https://api.github.com"
UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


def e(k, default=""):
    return os.environ.get(k, default)


def gh(method, path, body=None):
    req = urllib.request.Request(
        GH_API + path,
        data=json.dumps(body).encode() if body is not None else None,
        method=method,
        headers={
            "Authorization": "Bearer " + e("GH_TOKEN"),
            "Accept": "application/vnd.github+json",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            t = r.read().decode()
            return json.loads(t) if t.strip() else {}
    except urllib.error.HTTPError as ex:
        print(f"gh api error {ex.code} {method} {path}: {ex.read().decode()[:300]}")
        raise


def issue_comment(num, body):
    gh("POST", f"/repos/{e('REPO')}/issues/{num}/comments", {"body": body})


def comments(num):
    out, page = [], 1
    while True:
        batch = gh("GET", f"/repos/{e('REPO')}/issues/{num}/comments?per_page=100&page={page}")
        if not batch:
            break
        out += batch
        if len(batch) < 100:
            break
        page += 1
    return out


def extract_after_marker(cs, marker):
    """Texte qui suit la ligne contenant marker dans le dernier commentaire qui le porte."""
    for c in reversed(cs):
        lines = c.get("body", "").splitlines()
        for i, line in enumerate(lines):
            if marker in line:
                return "\n".join(lines[i + 1:]).strip(), c
    return None, None


def coder_post(path, payload):
    req = urllib.request.Request(
        e("CODER_URL").rstrip("/") + path,
        data=json.dumps(payload).encode(),
        method="POST",
        headers={
            "Coder-Session-Token": e("CODER_API_KEY"),
            "Content-Type": "application/json",
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 hermes-issue-to-coder/1.0",
            "Accept": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            t = r.read().decode()
            return r.status, (json.loads(t) if t.strip() else {})
    except urllib.error.HTTPError as ex:
        return ex.code, ex.read().decode()[:500]


def on_label(num, label, actor):
    cs = comments(num)
    if any("<!-- coder:chat -->" in c.get("body", "") for c in cs):
        print("chat already started for this issue")
        return 0

    # Le poseur du label doit etre un collaborateur ecriture (Hermes via PAT = bbouffaut, ou l'UI).
    try:
        perm = gh("GET", f"/repos/{e('REPO')}/collaborators/{urllib.parse.quote(actor)}/permission")
    except urllib.error.HTTPError:
        perm = {}
    role = perm.get("role_name", "")
    if role not in ("admin", "maintain", "write"):
        issue_comment(num, "<!-- hermes:notice -->\n"
                      f"Label `{label}` ignore : `{actor}` n'a pas les droits d'ecriture sur ce depot.")
        return 0

    # Un seul dev Coder a la fois sur le depot : les Issues `hermes:in-dev` ouvertes bloquent.
    q = urllib.parse.quote(f'repo:{e("REPO")} is:issue is:open label:"hermes:in-dev"')
    try:
        busy = gh("GET", f"/search/issues?q={q}").get("total_count", 0)
    except urllib.error.HTTPError:
        busy = 0
    if busy:
        issue_comment(num, "<!-- hermes:notice -->\n"
                      "⏳ Un dev Coder est deja en cours sur ce depot (label `hermes:in-dev`). "
                      "Relancer `hermes:go` quand il aura fini.")
        return 0

    prompt, _ = extract_after_marker(cs, "<!-- hermes:coder-prompt -->")
    if not prompt:
        issue_comment(num, "<!-- hermes:notice -->\n"
                      "❌ Aucun prompt Coder trouve : le commentaire `<!-- hermes:coder-prompt -->` est absent.")
        return 0

    title = f"{e('REPO')}#{num} — {e('ISSUE_TITLE')}"
    if len(title) > 180:
        title = title[:179] + "…"
    status, chat = coder_post("/api/v2/chats", {
        "organization_id": e("CODER_ORG_ID"),
        "client_type": "api",
        "title": title,
        "content": [{"type": "text", "text": prompt}],
        "labels": {"repo": e("REPO"), "issue": str(num), "source": "github-actions"},
    })
    if status != 201:
        snippet = str(chat).replace("<", "[").replace(">", "]")[:200]
        print(f"coder create chat failed: {status} {snippet}")
        issue_comment(num, "<!-- hermes:notice -->\n"
                      f"❌ Coder a refuse la creation du chat : HTTP {status}. detail: {snippet}")
        return 1
    chat_id = chat.get("id", "")
    issue_comment(num, f"<!-- coder:chat -->\n🤖 Chat Coder cree : `{chat_id}` — "
                       f"{e('CODER_URL')}/chats/{chat_id}")
    print(f"chat created {chat_id}")
    return 0


def on_comment(num):
    body = e("COMMENT_BODY")
    if e("COMMENT_AUTHOR_TYPE") == "Bot":
        print("bot comment, skipped")
        return 0
    head = body.lstrip()[:120]
    if any(head.startswith(m) for m in (
        "<!-- hermes:coder-prompt -->",
        "<!-- hermes:notice -->",
        "<!-- hermes:deploy-report -->",
        "<!-- coder:",
    )):
        print("marker comment, skipped")
        return 0

    cs = comments(num)
    _, chat_c = extract_after_marker(cs, "<!-- coder:chat -->")
    if not chat_c:
        print("no coder chat on this issue")
        return 0
    m = UUID_RE.search(chat_c.get("body", ""))
    if not m:
        print("no chat id")
        return 0
    chat_id = m.group(0)

    text = body
    if head.startswith("<!-- hermes:user-answer -->"):
        text = "\n".join(body.splitlines()[1:]).strip()

    status, _ = coder_post(f"/api/v2/chats/{chat_id}/messages", {
        "content": [{"type": "text",
                     "text": f"Reponse de {e('COMMENT_AUTHOR')} sur l'Issue #{num} "
                             f"(commentaire {e('COMMENT_ID')}):\n\n{text}"}],
        "busy_behavior": "queue",
    })
    if status not in (200, 201):
        issue_comment(num, "<!-- hermes:notice -->\n"
                      f"❌ Relais de ton commentaire vers le chat Coder impossible : HTTP {status}.")
        print(f"relay failed: {status}")
        return 1
    print("relayed")
    return 0


def main():
    event = e("EVENT_NAME")
    num = int(e("ISSUE_NUM"))
    if event == "issues":
        if e("LABEL_NAME") != "hermes:go":
            return 0
        return on_label(num, e("LABEL_NAME"), e("ACTOR"))
    if event == "issue_comment":
        return on_comment(num)
    return 0


if __name__ == "__main__":
    sys.exit(main())
