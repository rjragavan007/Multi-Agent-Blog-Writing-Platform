from pydantic import BaseModel, Field
from typing import TypedDict, List, Optional, Literal, Annotated
import operator
# -----------------------------
# Schemas
# -----------------------------
class Task(BaseModel):
    id: int
    title: str
    goal: str = Field(...,
        description="One sentence describing what the reader should be able to do/understand after this section.",)
    bullets: List[str] = Field(...,min_length=3,max_length=6,
        description="3 concrete, non-overlapping subpoints to cover in this section.",)
    target_words: int = Field(..., description="Target word count for this section (20–40).")
    tags: List[str] = Field(default_factory=list)
    requires_research: bool = False
    requires_citations: bool = False
    requires_code: bool = False
    evidence_urls:List[str]

class Plan(BaseModel):
    blog_title: str
    audience: str
    tone: str
    blog_kind: Literal["explainer", "tutorial", "news_roundup", "comparison", "system_design"] = "explainer"
    constraints: List[str] = Field(default_factory=list)
    tasks: List[Task]

class EvidenceItem(BaseModel):
    title: str
    url: str
    published_at: Optional[str] = None
    snippet: Optional[str] = None
    source: Optional[str] = None
    score: float = 0.0

class RouterDecision(BaseModel):
    needs_research: bool
    mode: Literal["closed_book", "hybrid", "open_book"]
    queries: List[str] = Field(default_factory=list)

class ImageSpec(BaseModel):
    placeholder: str = Field(..., description="e.g. [[IMAGE_1]]")
    filename: str = Field(..., description="Save under images/, e.g. qkv_flow.png")
    alt: str
    caption: str
    prompt: str = Field(..., description="Prompt to send to the image model.")
    size: Literal["1024x1024", "1024x1536", "1536x1024"] = "1024x1024"
    quality: Literal["low", "medium", "high"] = "medium"

class GlobalImagePlan(BaseModel):
    md_with_placeholders: str
    images: List[ImageSpec] = Field(default_factory=list)

class State(TypedDict):
    topic: str

    # RouterDecision/Router Node
    mode: str
    needs_research: bool
    queries: List[str]

    # EvidenceItem/Research Node
    evidence: List[EvidenceItem]

    # Plan/Orchestrator Node
    plan: Optional[Plan]

    # Workers Node
    sections: Annotated[List[tuple[int, str]], operator.add]  # (task_id, section_md)

    # Reducer + Image Generation Subgraph

    # Merging sections 
    merged_md: str

    # Add Placeholders and Image specs => decide_images
    md_with_placeholders: str
    image_specs: List[dict]

    # Final
    final: str