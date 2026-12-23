from __future__ import annotations
import uuid
import operator
import os
import re
from datetime import date, timedelta
from pathlib import Path
from typing import TypedDict, List, Optional, Literal, Annotated
from utils.prompt import *
from utils.models import *
from utils.llm_routing import invoke_routed
from pydantic import BaseModel, Field

from langgraph.graph import StateGraph, START, END
from langgraph.types import Send

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_community.tools.tavily_search import TavilySearchResults

from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama
from langchain_google_genai import ChatGoogleGenerativeAI

import psycopg
from psycopg.rows import dict_row
from langgraph.checkpoint.postgres import PostgresSaver
from dotenv import load_dotenv

import requests
import trafilatura


_PAGE_CACHE: dict[str, str] = {}
MAX_PAGE_CHARS = 4000  

load_dotenv()

def get_database_url():
    database_url = os.getenv("DATABASE_URL")

    if not database_url:
        raise ValueError("DATABASE_URL is missing. Please add your Render PostgreSQL Database URL to .env")

    return database_url

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is missing. Please add it to your .env file.")
llm = ChatGroq(model="openai/gpt-oss-20b",api_key=GROQ_API_KEY)
# GEMINI_API_KEY=os.getenv("GEMINI_API_KEY")
# if not GEMINI_API_KEY:
#     raise ValueError("GEMINI_API_KEY is missing. Please add it to your .env file.")
# llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash",google_api_key=GEMINI_API_KEY)

# -----------------------------
# 3) Router (decide upfront)
# -----------------------------
def router_node(state: State) -> dict:
    
    topic = state["topic"]
    decider = llm.with_structured_output(RouterDecision)
    decision = decider.invoke(
        [
            SystemMessage(content=ROUTER_SYSTEM),
            HumanMessage(content=f"Topic: {topic}"),
        ]
    )

    return {
        "needs_research": decision.needs_research,
        "mode": decision.mode,
        "queries": decision.queries,}

def route_next(state: State) -> str:
    return "research" if state["needs_research"] else "orchestrator"

# -----------------------------
# 4) Research (Tavily) 
# -----------------------------
def _tavily_search(query: str, max_results: int = 4) -> List[dict]:
    tool = TavilySearchResults(max_results=max_results)
    results = tool.invoke({"query": query})

    normalized: List[dict] = []
    for r in results or []:
        snippet = r.get("content") or r.get("snippet") or ""
        normalized.append(
            {
                "title": r.get("title") or "",
                "url": r.get("url") or "",
                "snippet": snippet[:1200],
                "published_at": r.get("published_date") or r.get("published_at"),
                "source": r.get("source"),
                "score": r.get("score") or 0.0,
            }
        )
    return normalized

def research_node(state: State) -> dict:
    queries = (state.get("queries", []) or [])[:10]
    max_results = 4   # fetch 4 per query
    top_k = 2         # keep the best 2 results per query

    raw_results: List[dict] = []
    for q in queries:
        try:
            results = _tavily_search(q, max_results=max_results)
        except Exception as e:
            print(f"Search failed for '{q}': {e}")
            continue

        results = [r for r in results if r["url"]]# drop empty URLs first
        # Among the max_results=4, we keep the best 2 urls based on relevancy for each query.
        # Sorting later in worker node can lead to no url related to specific section
        results.sort(key=lambda r: r["score"], reverse=True)  # best first
        raw_results.extend(results[:top_k])

    dedup: dict[str, EvidenceItem] = {}
    for result in raw_results:
        url = result["url"]
        if url not in dedup or result["score"] > dedup[url].score:
            dedup[url] = EvidenceItem(**result)

    items = sorted(dedup.values(), key=lambda e: e.score, reverse=True)
    for i, e in enumerate(items, 1):
        # Maintain the task id so that it helps to reference and avoid repeated url mentions in .md file
        e.id = i

    return {"evidence": items}

    return {"evidence": list(dedup.values())}
# -----------------------------
# 5) Orchestrator (Plan)
# -----------------------------
def orchestrator_node(state: State) -> dict:
    llm = ChatGroq(model="openai/gpt-oss-20b",api_key=GROQ_API_KEY,max_tokens=4000)
    planner = llm.with_structured_output(Plan,method="json_schema",)

    evidence = state.get("evidence", []) or []

    mode = state.get("mode", "closed_book")

    lines = []
    for e in evidence:
        # Snippet's size is reduced to 200 as orchestrator node only performs the planning and assign tasks for each section
        snippet = (e.snippet or "")[:200].replace("\n", " ")
        lines.append(f"{e.title} | {e.id} | {snippet}")
    evidence_text = "\n".join(lines) or "(none)"

    plan = planner.invoke(
        [
            SystemMessage(content=ORCH_SYSTEM),
            HumanMessage(
                content=(
                    f"Topic: {state['topic']}\n"
                    f"Mode: {mode}\n\n"
                    f"Evidence (ONLY use for fresh claims; may be empty):\n"
                    f"{evidence_text}"
                )
            ),
        ]
    )
    
    return {"plan": plan}

# -----------------------------
# 6) Fanout
# -----------------------------
def fanout(state: State):
    return [
        Send(
            "worker",
            {
                "task": task.model_dump(),
                "topic": state["topic"],
                "mode": state["mode"],
                "plan": state["plan"].model_dump(),
                "evidence": [e.model_dump() for e in state.get("evidence", [])],
            },
        )
        for task in state["plan"].tasks]

# -----------------------------
# 7) Worker (write one section)
# -----------------------------
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

def scrape_url(url: str) -> str:
    """Return the page's main content as markdown, or "" if anything fails."""
    if url in _PAGE_CACHE:
        return _PAGE_CACHE[url]

    text = ""
    try:
        resp = requests.get(url, headers=HEADERS, timeout=8)
        resp.raise_for_status()
        text = trafilatura.extract(
            resp.text,
            output_format="markdown",
            include_tables=True,
            include_comments=False,
        ) or ""
    except Exception as e:
        print(f"Scrape failed for {url}: {e}")

    # convert "======" decorators to "===" only length of 3
    text = re.sub(r"([=\-*~])\1{4,}", r"\1\1\1", text)
    # trailing space removal
    text = re.sub(r"[ \t]+\n", "\n", text)
    # 5) runs of blank lines -> one blank line (keep this last)
    text = re.sub(r"\n{3,}", "\n\n", text)

    if len(text) < 200:# too little to help -> caller uses the snippet
        text = ""
    elif len(text) > MAX_PAGE_CHARS:
        text = text[:MAX_PAGE_CHARS]

    if text:
        _PAGE_CACHE[url]=text
    return text

def worker_node(payload: dict) -> dict:
    task = Task(**payload["task"])
    # print("TASK:\n",task)

    plan = Plan(**payload["plan"])
    # print("Plan:\n",plan)

    evidence = [EvidenceItem(**e) for e in payload.get("evidence", [])]
    # print("Evidence:\n",evidence)
    topic = payload["topic"]
    mode = payload.get("mode", "closed_book")
 
    bullets_text = "\n- " + "\n- ".join(task.bullets)

    print(len(evidence), [e.id for e in evidence], task.evidence_ids,
      task.requires_research, task.requires_citations)
    
    # only this task's URLs, and only ones that really exist in evidence
    wanted = set(task.evidence_ids)


    picked = [e for e in evidence if e.id in wanted]
    # print("\n\n\npicked:\n\n\n",picked)
    # research sections must not write from memory: fall back to the best 2 by score
    if not picked and (task.requires_research or task.requires_citations):
        picked = sorted(evidence, key=lambda e: e.score, reverse=True)[:2]

    parts = []
    for e in picked:
        content = scrape_url(e.url) or e.snippet or ""
        parts.append(f"[{e.id}] {e.title}\n{content}")
    # print("\n\n\nparts:\n\n\n",parts)

    evidence_text = "\n\n---\n\n".join(parts) or "(none)"

    try:
        section_md = invoke_routed(
            [
                SystemMessage(content=WORKER_SYSTEM), 
                HumanMessage(
                    content=(
                        f"Blog title: {plan.blog_title}\n"
                        f"Audience: {plan.audience}\n"
                        f"Tone: {plan.tone}\n"
                        f"Blog kind: {plan.blog_kind}\n"
                        f"Constraints: {plan.constraints}\n"
                        f"Topic: {topic}\n"
                        f"Mode: {mode}\n\n"
                        f"Section title: {task.title}\n"
                        f"Goal: {task.goal}\n"
                        f"Target words: {task.target_words}\n"
                        f"Tags: {task.tags}\n"
                        f"requires_research: {task.requires_research}\n"
                        f"requires_citations: {task.requires_citations}\n"
                        f"requires_code: {task.requires_code}\n"
                        f"Bullets:{bullets_text}\n\n"
                        f"Evidence (cite ONLY with these [id] numbers):\n{evidence_text}\n"                  
                    ))],
                requires_code=task.requires_code,
                spread=task.id,)
    except Exception as e:
        print(f"Worker failed for section {task.id}: {e}")
        section_md = f"## {task.title}\n\n_[This section could not be generated.]_"

    return {"sections": [(task.id, section_md)]}

# ============================================================
# 8) ReducerWithImages (subgraph)
#    decide_images ->  merge_content ->generate_and_place_images
# ============================================================
def _assemble(plan, sections, after=None) -> str:
    """Join sections in task order. `after` maps task_id -> placeholder to add after that section."""
    after = after or {}
    parts = []
    for task_id, md in sorted(sections, key=lambda x: x[0]):
        parts.append(md)
        if task_id in after:
            parts.append(after[task_id])
    return f"# {plan.blog_title}\n\n" + "\n\n".join(parts).strip() + "\n"

def _md_filename(title: str) -> str:
    name = re.sub(r"[^\w\s-]", "", title).strip().lower()
    name = re.sub(r"[-\s]+", "_", name)
    return (name[:80] or "blog") + ".md"

_CODE_RE = re.compile(r"```.*?```|`[^`\n]*`", re.DOTALL)
# removed code blocks temporarily

# for finding [1],[2] => URL references
_CITE_RE = re.compile(r"\[(\d+)\]")

def add_references(md: str, evidence) -> str:
    by_id = {e.id: e for e in evidence}
    # code is replacedd with "" as code like arr[1] may be considered as referencing to URL link [1]
    text = _CODE_RE.sub("", md) # ignore arr[1] inside code
    cited = sorted({int(n) for n in _CITE_RE.findall(text)} & by_id.keys())
    print(cited)
    if not cited:
        return md
    refs = "\n\n".join(f"[{i}] {by_id[i].title} - {by_id[i].url}" for i in cited)
    return md + f"\n\n## References\n\n{refs}\n"

def merge_content(state: State) -> dict:
    plan = state["plan"]
    md = _assemble(plan, state["sections"])
    md = add_references(md, state.get("evidence", []) or [])
    Path(_md_filename(plan.blog_title)).write_text(md, encoding="utf-8")
    return {"final": md}

def decide_images(state: State) -> dict:
    planner = llm.with_structured_output(GlobalImagePlan)
    plan = state["plan"]
    assert plan is not None

    # outline only: id | title | goal | bullets (no article text)
    outline = "\n".join(
        f"{t.id} | {t.title} | {t.goal} | " + "; ".join(t.bullets)
        for t in plan.tasks
    )

    image_plan = planner.invoke(
        [
            SystemMessage(content=DECIDE_IMAGES_SYSTEM),
            HumanMessage(
                content=(
                    f"Blog kind: {plan.blog_kind}\n"
                    f"Topic: {state['topic']}\n\n"
                    f"Outline:\n{outline}"
                )),])

    # keep max 2 specs, only for sections that exist, one per section,
    # and number the placeholders ourselves so they are always unique
    section_ids = {task_id for task_id, _ in state["sections"]}
    specs, used = [], set()
    for img in image_plan.images:
        if len(specs) == 2:
            break
        if img.after_task_id in section_ids and img.after_task_id not in used:
            # Manually changing image place holder to avoid replacing issues later.
            spec = img.model_dump()
            spec["placeholder"] = f"[[IMAGE_{len(specs) + 1}]]"
            specs.append(spec)
            used.add(img.after_task_id)

    after = {s["after_task_id"]: s["placeholder"] for s in specs}
    merged_md_with_placeholders = _assemble(plan, state["sections"], after)

    return {"image_specs": specs, "merged_md": merged_md_with_placeholders}

def _gemini_generate_image_bytes(prompt: str) -> bytes:
    """
    Returns raw image bytes generated by Gemini.
    """
    from google import genai
    from google.genai import types

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY is not set.")

    client = genai.Client(api_key=api_key)

    resp = client.models.generate_content(
        model="gemini-2.5-flash-image",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_modalities=["IMAGE"],
            safety_settings=[
                types.SafetySetting(
                    category="HARM_CATEGORY_DANGEROUS_CONTENT",
                    threshold="BLOCK_ONLY_HIGH",
                )
            ],
        ),
    )

    # Depending on SDK version, parts may hang off resp.candidates[0].content.parts
    parts = getattr(resp, "parts", None)
    if not parts and getattr(resp, "candidates", None):
        try:
            parts = resp.candidates[0].content.parts
        except Exception:
            parts = None

    if not parts:
        raise RuntimeError("No image content returned (safety/quota/SDK change).")

    for part in parts:
        inline = getattr(part, "inline_data", None)
        if inline and getattr(inline, "data", None):
            return inline.data

    raise RuntimeError("No inline image bytes found in response.")

def generate_and_place_images(state: State) -> dict:
    plan = state["plan"]
    assert plan is not None

    md = state.get("merged_md")
    image_specs = state.get("image_specs", []) or []

    images_dir = Path("images")
    images_dir.mkdir(exist_ok=True)

    for spec in image_specs:  # an empty list simply skips this loop
        placeholder = spec["placeholder"]
        filename = Path(spec["filename"]).name  # no folders from the LLM
        out_path = images_dir / filename

        # generate only if needed
        if not out_path.exists():
            try:
                img_bytes = _gemini_generate_image_bytes(spec["prompt"])
                out_path.write_bytes(img_bytes)
            except Exception as e:
                # graceful fallback: keep doc usable
                prompt_block = (
                    f"> **[IMAGE GENERATION FAILED]** {spec.get('caption','')}\n>\n"
                    f"> **Alt:** {spec.get('alt','')}\n>\n"
                    f"> **Prompt:** {spec.get('prompt','')}\n>\n"
                    f"> **Error:** {e}\n"
                )
                md = md.replace(placeholder, prompt_block)
                continue

        img_md = f"![{spec['alt']}](images/{filename})\n*{spec['caption']}*"
        md = md.replace(placeholder, img_md)

    Path(_md_filename(plan.blog_title)).write_text(md, encoding="utf-8")
    return {"final": md}

# build reducer subgraph
reducer_graph = StateGraph(State)
# add nodes
reducer_graph.add_node("decide_images", decide_images)
reducer_graph.add_node("generate_and_place_images", generate_and_place_images)
# add edges
reducer_graph.add_edge(START, "decide_images")
reducer_graph.add_edge("decide_images", "generate_and_place_images")
reducer_graph.add_edge("generate_and_place_images", END)
reducer_subgraph = reducer_graph.compile()

# -----------------------------
# 9) Build main graph
# -----------------------------
g = StateGraph(State)
g.add_node("router", router_node)
g.add_node("research", research_node)
g.add_node("orchestrator", orchestrator_node)
g.add_node("worker", worker_node)
g.add_node("merge_content",merge_content)
# g.add_node("reducer", reducer_subgraph)

g.add_edge(START, "router")
g.add_conditional_edges("router", route_next, {"research": "research", "orchestrator": "orchestrator"})
g.add_edge("research", "orchestrator")
g.add_conditional_edges("orchestrator", fanout, ["worker"])
g.add_edge("worker", "merge_content")
g.add_edge("merge_content",END)
# g.add_edge("reducer", END)

# =========================
# PostgreSQL Checkpointer
# =========================
DATABASE_URL = get_database_url()
_conn = psycopg.connect(
    DATABASE_URL,
    autocommit=True,
    row_factory=dict_row
)
checkpointer = PostgresSaver(_conn)
checkpointer.setup()
app = g.compile(checkpointer=checkpointer)
# -----------------------------
# 10) Runner
# -----------------------------
def run(topic: str, as_of: Optional[str] = None):
    config = {
        "configurable": {
            "thread_id": uuid.uuid4().hex
        }
    }

    if as_of is None:
        as_of = date.today().isoformat()

    out = app.invoke(
        {
            "topic": topic,
            "mode": "",
            "needs_research": False,
            "queries": [],
            "evidence": [],
            "plan": None,
            "as_of": as_of,
            "recency_days": 7,
            "sections": [],
            "merged_md": "",
            "image_specs": [],
            "final": "",
        }, config=config
    )
    return out

if __name__ == "__main__":
    run("How Animations are changing in 2026 due to AI?")