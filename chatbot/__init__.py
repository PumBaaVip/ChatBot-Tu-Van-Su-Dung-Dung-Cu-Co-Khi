"""Gói xử lý cốt lõi của MECH AI (Pure ML: Vision CNN + NLP Intent ML + SQLite)."""

from chatbot.database import MechAIDatabase
from chatbot.intent_predictor import IntentPredictor
from chatbot.knowledge_repository import Answer, KnowledgeRepository
from chatbot.model_router import ModelCandidateInfo, ModelRouteDecision, ModelRouter
from chatbot.service import (
    INITIAL_GREETING_VI,
    SUGGESTED_QUESTIONS_VI,
    ChatService,
    Reply,
    TurnAttachment,
    TurnResult,
    UploadedImagePayload,
)
from chatbot.text_normalizer import normalize_text
from chatbot.tool_matcher import ToolMatcher
from chatbot.vision_predictor import PredictionCandidate, PredictionResult, ToolPredictor

__all__ = [
    "Answer",
    "ChatService",
    "INITIAL_GREETING_VI",
    "IntentPredictor",
    "KnowledgeRepository",
    "MechAIDatabase",
    "ModelCandidateInfo",
    "ModelRouteDecision",
    "ModelRouter",
    "PredictionCandidate",
    "PredictionResult",
    "Reply",
    "SUGGESTED_QUESTIONS_VI",
    "ToolMatcher",
    "ToolPredictor",
    "TurnAttachment",
    "TurnResult",
    "UploadedImagePayload",
    "normalize_text",
]
