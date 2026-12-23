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
    bullets: List[str] = Field(...,max_length=3,
        description="3 concrete, non-overlapping subpoints to cover in this section.",)
    target_words: int = Field(..., description="Target word count for this section (200–300).")
    tags: List[str] = Field(default_factory=list)
    requires_research: bool = False
    requires_citations: bool = False
    requires_code: bool = False
    evidence_ids: List[int] = Field(default_factory=list,
        description="1-2 ids copied exactly from the provided Evidence; [] if none.")   # was evidence_urls

class Plan(BaseModel):
    blog_title: str
    audience: str
    tone: str
    blog_kind: Literal["explainer", "tutorial", "news_roundup", "comparison", "system_design"] = "explainer"
    constraints: List[str] = Field(default_factory=list)
    tasks: List[Task]

class EvidenceItem(BaseModel):
    id: int = 0          # NEW, assigned in research_node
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
    after_task_id: int = Field(..., description="id of the section this image follows")
    filename: str = Field(..., description="Save under images/, e.g. qkv_flow.png")
    alt: str
    caption: str
    prompt: str = Field(..., description="Prompt to send to the image model.")
    size: Literal["1024x1024", "1024x1536", "1536x1024"] = "1024x1024"
    quality: Literal["low", "medium", "high"] = "medium"
    

class GlobalImagePlan(BaseModel):
    images: List[ImageSpec] = Field(default_factory=list)


class State(TypedDict):
    topic: str
    as_of:str
    recency_days:int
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
    image_specs: List[dict]

    # Final
    final: str