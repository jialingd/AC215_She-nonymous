"""One-off: wire the MS4 additions into files that this change edits only in a few lines.

    python3 scripts/ms4_apply_patches.py        # from the repo root; safe to run twice (skips what is done)

1. src/api-service/api/main.py   include the routers of api/post_search.py (/api/posts/search), api/chat.py
                                 (/api/chat) and api/warmup.py (/api/warmup + the warm-up middleware); docstring lines
2. .github/workflows/ci.yml      run the frontend unit tests (Vitest) in the lint job, after ESLint
3. .dockerignore                 keep the frontend's dist/ (Vite build output) out of the build context
4. scripts/deploy_api.sh         --cpu-boost, and API_MIN_INSTANCES (default 0) instead of a fixed --min-instances=0
5. old vanilla-JS frontend       src/frontend-app/app.js and styles.css are replaced by src/ (git rm)
Delete this script afterwards; it is not needed again.
"""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
done = []

POSTS = ("# --------------------------------------------------------------------------- MS4: post search, assistant, warm-up\n"
         "# Routers of the MS4 modules. Included at the end: they read latest() / _load() / post_card() / retrieve() from\n"
         "# this module at call time.\n"
         "from api.post_search import router as post_search_router  # noqa: E402\n\n"
         "app.include_router(post_search_router)\n")
CHAT = ("from api import warmup  # noqa: E402\n"
        "from api.chat import router as chat_router  # noqa: E402\n\n"
        "app.include_router(chat_router)  # POST /api/chat: the assistant (api/chat.py)\n"
        "app.include_router(warmup.router)  # GET /api/warmup: warm-up progress\n"
        "# the first request starts the warm-up; requests wait for the data they need instead of loading it twice\n"
        "app.middleware(\"http\")(warmup.wait_until_ready)\n")
DOC = ("GET /api/posts/search?q=...    MS4: any term over every warehouse post -> weekly mention curve (api/post_search.py)\n"
       "POST /api/chat                 MS4: the assistant, a tool-using agent (Gemini), streamed as SSE (api/chat.py)\n"
       "GET /api/warmup                MS4: progress of the start-up warm-up (api/warmup.py)\n")


def patch(rel: str, marker: str, fn) -> None:
    p = ROOT / rel
    text = p.read_text()
    if marker in text:
        print(f"= {rel}: already patched")
        return
    new = fn(text)
    if new == text:
        sys.exit(f"! {rel}: anchor not found, patch it by hand (see the docstring of this script)")
    p.write_text(new)
    done.append(rel)
    print(f"+ {rel}")


def main_py(text: str) -> str:
    if "post_search_router" in text:  # the first MS4 patch (post search only) was applied already
        text = text.replace("app.include_router(post_search_router)\n", "app.include_router(post_search_router)\n" + CHAT, 1)
        return text.replace("(api/post_search.py)\n", "(api/post_search.py)\n" + DOC.split("\n", 1)[1], 1)
    text = text.replace("\ndef main() -> None:", "\n" + POSTS + CHAT + "\n\ndef main() -> None:", 1)
    return re.sub(r"(GET /api/search\?q=[^\n]*\n)", lambda m: m.group(1) + DOC, text, count=1)


def ci_yml(text: str) -> str:
    m = re.search(r"^( *)npx eslint \.\n", text, flags=re.M)
    if not m:
        return text
    return text[:m.end()] + f"{m.group(1)}npm run test:unit   # Vitest: frontend unit tests (src/**/*.test.js)\n" \
        + text[m.end():]


def dockerignore(text: str) -> str:
    return text.replace("**/node_modules/\n", "**/node_modules/\n**/dist/\n", 1)


def deploy_api(text: str) -> str:
    text = text.replace("--min-instances=0 ", '--min-instances="${API_MIN_INSTANCES:-0}" --cpu-boost ', 1)
    return text.replace(
        "# --min-instances 0 scale to zero: no cost while idle (a cold start downloads the snapshot, ~30-60 s)\n",
        "# --min-instances API_MIN_INSTANCES, default 0 = scale to zero (no cost while idle, but a cold start loads the\n"
        "# snapshot). Set API_MIN_INSTANCES=1 for demos / grading: one warm instance, no cold start.\n"
        "# --cpu-boost extra CPU while an instance starts (faster cold starts, billed only during start-up)\n", 1)


patch("src/api-service/api/main.py", "chat_router", main_py)
patch(".github/workflows/ci.yml", "npm run test:unit", ci_yml)
patch(".dockerignore", "**/dist/", dockerignore)
patch("scripts/deploy_api.sh", "--cpu-boost", deploy_api)

old = [f for f in ("src/frontend-app/app.js", "src/frontend-app/styles.css") if (ROOT / f).exists()]
if old:
    subprocess.run(["git", "rm", "-q", *old], cwd=ROOT, check=True)
    print("- removed", ", ".join(old))
print("done" if done or old else "nothing to do")
