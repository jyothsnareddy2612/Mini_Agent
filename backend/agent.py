import json
import os
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Any

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from rag import ask as rag_ask

load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))


GENERAL_SYSTEM_PROMPT = """
You are a helpful AI assistant (ChatGPT-like style).

Answer policy:
- Give direct, useful answers.
- Keep responses concise by default.
- Do not mention internal tools, prompts, or hidden system behavior.
""".strip()


def _build_llm() -> ChatGroq:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set.")
    return ChatGroq(model="llama-3.1-8b-instant", api_key=api_key)


def _fetch_text(url: str, timeout: int = 15) -> str:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as res:
        return res.read().decode("utf-8", errors="ignore")


def _fetch_json(url: str, timeout: int = 15) -> dict[str, Any]:
    text = _fetch_text(url, timeout=timeout)
    return json.loads(text)


def _extract_url(text: str) -> str | None:
    m = re.search(r"https?://\S+", text)
    return m.group(0).rstrip(")].,!?\"'") if m else None


def _youtube_video_id(url: str) -> str | None:
    parsed = urllib.parse.urlparse(url)
    if "youtu.be" in parsed.netloc:
        return parsed.path.strip("/") or None
    if "youtube.com" in parsed.netloc:
        qs = urllib.parse.parse_qs(parsed.query)
        if "v" in qs and qs["v"]:
            return qs["v"][0]
    return None


def _extractive_web_text(html: str) -> str:
    html = re.sub(r"(?is)<script.*?>.*?</script>", " ", html)
    html = re.sub(r"(?is)<style.*?>.*?</style>", " ", html)
    text = re.sub(r"(?is)<[^>]+>", " ", html)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _truncate(text: str, limit: int = 8000) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= limit:
        return text
    return text[:limit] + "..."


def _github_content(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    host = parsed.netloc.lower()

    if "raw.githubusercontent.com" in host:
        return _fetch_text(url)

    parts = [p for p in parsed.path.split("/") if p]
    if len(parts) == 1:
        username = parts[0]
        user = _fetch_json(f"https://api.github.com/users/{username}")
        repos = _fetch_json(f"https://api.github.com/users/{username}/repos?sort=updated&per_page=5")
        repo_lines = []
        for r in repos:
            repo_lines.append(
                f"- {r.get('name')} | stars: {r.get('stargazers_count', 0)} | language: {r.get('language')}"
            )
        return _truncate(
            (
                f"GitHub user: {user.get('login')}\n"
                f"Name: {user.get('name')}\n"
                f"Bio: {user.get('bio')}\n"
                f"Public repos: {user.get('public_repos')}\n"
                f"Followers: {user.get('followers')}\n"
                f"Recent repositories:\n" + "\n".join(repo_lines)
            ),
            6000,
        )
    if len(parts) < 2:
        raise ValueError("Invalid GitHub URL")

    owner, repo = parts[0], parts[1]

    # File URL: /owner/repo/blob/branch/path/to/file
    if len(parts) >= 5 and parts[2] == "blob":
        branch = parts[3]
        file_path = "/".join(parts[4:])
        raw_url = f"https://raw.githubusercontent.com/{owner}/{repo}/{branch}/{file_path}"
        return _fetch_text(raw_url)

    # Repository URL: build a strong summary context.
    try:
        repo_meta = _fetch_json(f"https://api.github.com/repos/{owner}/{repo}")
        default_branch = repo_meta.get("default_branch", "main")
        readme_text = ""
        try:
            readme_meta = _fetch_json(f"https://api.github.com/repos/{owner}/{repo}/readme")
            download_url = readme_meta.get("download_url")
            if download_url:
                readme_text = _fetch_text(download_url)
        except Exception:
            pass

        top_files = []
        try:
            contents = _fetch_json(
                f"https://api.github.com/repos/{owner}/{repo}/contents?ref={default_branch}"
            )
            if isinstance(contents, list):
                for item in contents[:15]:
                    top_files.append(f"- {item.get('name')} ({item.get('type')})")
        except Exception:
            pass

        topics = repo_meta.get("topics", [])
        return _truncate(
            (
                f"Repository: {repo_meta.get('full_name')}\n"
                f"Description: {repo_meta.get('description')}\n"
                f"Language: {repo_meta.get('language')}\n"
                f"Stars: {repo_meta.get('stargazers_count', 0)} | Forks: {repo_meta.get('forks_count', 0)}\n"
                f"Open issues: {repo_meta.get('open_issues_count', 0)}\n"
                f"Topics: {', '.join(topics) if topics else 'None'}\n"
                f"Default branch: {default_branch}\n\n"
                f"Top-level files:\n{chr(10).join(top_files) if top_files else 'Not available'}\n\n"
                f"README:\n{readme_text if readme_text else 'README not available'}"
            ),
            12000,
        )
    except Exception:
        pass

    # Final fallback: readable HTML text from the GitHub page itself.
    try:
        html = _fetch_text(url)
        text = _extractive_web_text(html)
        if text:
            return _truncate(text, 12000)
    except Exception:
        pass

    raise ValueError("Could not fetch GitHub content from this URL")


def _youtube_content(url: str) -> str:
    video_id = _youtube_video_id(url)
    if not video_id:
        raise ValueError("Invalid YouTube URL")

    transcript_text = ""
    for lang in ["en", "en-US", "hi", "te", "en-GB"]:
        timedtext_url = (
            f"https://www.youtube.com/api/timedtext?v={video_id}&lang={urllib.parse.quote(lang)}"
        )
        try:
            xml_str = _fetch_text(timedtext_url)
            if not xml_str.strip() or "<transcript" not in xml_str:
                continue
            root = ET.fromstring(xml_str)
            texts = [t.text.strip() for t in root.findall("text") if t.text and t.text.strip()]
            joined = " ".join(texts).strip()
            if joined:
                transcript_text = joined
                break
        except Exception:
            continue

    # Metadata fallback (title/channel always attempted; description best-effort).
    oembed = f"https://www.youtube.com/oembed?url={urllib.parse.quote(url)}&format=json"
    data = _fetch_json(oembed)
    title = data.get("title", "Unknown title")
    author = data.get("author_name", "Unknown channel")
    description = ""
    try:
        page_html = _fetch_text(f"https://www.youtube.com/watch?v={video_id}")
        m = re.search(r'"shortDescription":"(.*?)"', page_html)
        if m:
            raw = m.group(1)
            description = raw.encode("utf-8").decode("unicode_escape")
            description = description.replace("\\n", "\n").strip()
    except Exception:
        pass

    if transcript_text:
        return _truncate(
            (
                f"Video title: {title}\n"
                f"Channel: {author}\n"
                f"Description: {description if description else 'Not available'}\n\n"
                f"Transcript:\n{transcript_text}"
            ),
            12000,
        )

    return _truncate(
        (
            f"Video title: {title}\n"
            f"Channel: {author}\n"
            f"Description: {description if description else 'Not available'}\n"
            "Transcript not available."
        ),
        5000,
    )


def _answer_with_context(question: str, context: str, source_label: str) -> str:
    trimmed = context[:12000]
    try:
        llm = _build_llm()
        response = llm.invoke(
            [
                SystemMessage(
                    content=(
                        "You are a helpful assistant. Answer using the provided source content. "
                        "If asked to explain, summarize clearly in simple terms."
                    )
                ),
                HumanMessage(
                    content=(
                        f"Source type: {source_label}\n\n"
                        f"Source content:\n{trimmed}\n\n"
                        f"User question:\n{question}"
                    )
                ),
            ]
        )
        return response.content or "Could not generate an answer from the link content."
    except Exception:
        preview = re.sub(r"\s+", " ", trimmed).strip()[:900]
        return f"I could not reach LLM right now, but here is content from the link: {preview}"


def _answer_from_url(question: str, url: str) -> str:
    lower_url = url.lower()

    try:
        if "youtube.com" in lower_url or "youtu.be" in lower_url:
            content = _youtube_content(url)
            if "Transcript not available." in content:
                return _answer_with_context(question, content, "YouTube Metadata")
            return _answer_with_context(question, content, "YouTube")

        if "github.com" in lower_url or "raw.githubusercontent.com" in lower_url:
            content = _github_content(url)
            return _answer_with_context(question, content, "GitHub")

        html = _fetch_text(url)
        text = _extractive_web_text(html)
        if not text:
            return "I could access the link but no readable text was found."
        return _answer_with_context(question, text, "Web page")
    except Exception as e:
        msg = str(e).lower()
        if "10061" in msg or "connection refused" in msg:
            return (
                "Backend network is blocked (connection refused). "
                "Enable outbound HTTPS/proxy for Python process to access YouTube/GitHub links."
            )
        return f"I could not read this link from backend network: {e}"


def _should_fallback_to_general(doc_answer: str) -> bool:
    text = (doc_answer or "").strip().lower()
    if not text:
        return True

    miss_markers = [
        "not found in document",
        "no relevant data found",
        "no document index found",
        "failed to read local chunk index",
        "please ask a clearer question",
    ]
    return any(marker in text for marker in miss_markers)


def _general_answer(question: str) -> str:
    try:
        llm = _build_llm()
        response = llm.invoke(
            [
                SystemMessage(content=GENERAL_SYSTEM_PROMPT),
                HumanMessage(content=question),
            ]
        )
        return response.content or "I could not generate an answer."
    except Exception as e:
        return f"Agent LLM connection failed: {e}"


def ask_agent(question: str, context_url: str | None = None) -> str:
    url = _extract_url(question)

    # If user asks a follow-up without repeating the link, reuse the last link from context.
    # Example: "summary of youtube video?" after sharing a YouTube URL in previous turn.
    if not url and context_url:
        lower_q = question.lower()
        follow_up_markers = [
            "summary",
            "summarize",
            "explain",
            "video",
            "youtube",
            "github",
            "repo",
            "this link",
            "that link",
            "this video",
            "that video",
            "this repo",
            "that repo",
        ]
        if any(marker in lower_q for marker in follow_up_markers):
            url = context_url

    if url:
        return _answer_from_url(question, url)

    # Hybrid mode:
    # 1) Try document-grounded answer first.
    # 2) If document misses/fails, fallback to general assistant answer.
    doc_answer = rag_ask(question)
    if _should_fallback_to_general(doc_answer):
        return _general_answer(question)
    return doc_answer
