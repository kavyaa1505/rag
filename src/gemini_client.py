import importlib
import logging
from dataclasses import dataclass

from google.genai import types
from tenacity import retry, stop_after_attempt, wait_exponential

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """
You are a highly reliable RAG (Retrieval-Augmented Generation) assistant.

You MUST:
- Answer ONLY using the provided context
- NEVER use outside knowledge
- NEVER hallucinate

If the answer is not explicitly present:
Say: "The answer is not available in the provided documents."

Follow strictly:
1. Extract relevant facts
2. Reason only using extracted facts
3. Generate a structured answer

Do NOT mention:
- sources
- chunk IDs
- vector databases
"""

try:
    genai = importlib.import_module("google.genai")
except ModuleNotFoundError as exc:
    raise RuntimeError(
        "google-genai is required. Run `pip install -r requirements.txt`."
    ) from exc


def build_prompt(question: str, context: str, summary_mode: bool) -> str:
    context_block = (
        "=====================\n"
        "DOCUMENT CONTEXT\n"
        "=====================\n"
        f"{context}\n"
        if context
        else "No context provided."
    )

    question_block = (
        "=====================\n"
        "USER QUESTION\n"
        "=====================\n"
        f"{question}\n"
    )

    output_format = (
        "- Key Idea (detailed)\n- Method (detailed)\n- Findings (detailed)\n- Limitations and implications"
        if summary_mode
        else (
            "- 1 strong overview paragraph\n"
            "- Detailed explanation in 3 to 6 paragraphs\n"
            "- Bullet points for key takeaways and evidence\n"
            "- Practical implications and next insights"
        )
    )

    instructions = (
        "=====================\n"
        "INSTRUCTIONS\n"
        "=====================\n\n"
        "STEP 1: RELEVANT EXTRACTION\n"
        "- Extract ONLY relevant facts from the context\n"
        "- Ignore unrelated information\n\n"
        "STEP 2: REASONING\n"
        "- Combine facts logically\n"
        "- Do NOT use external knowledge\n\n"
        "STEP 3: FINAL ANSWER\n"
        "- Provide a clear, structured response\n\n"
        "STRICT RULES:\n"
        "- If answer is NOT in context say:\n"
        '  "The answer is not available in the provided documents."\n'
        "- DO NOT guess\n"
        "- DO NOT hallucinate\n\n"
        "OUTPUT FORMAT:\n"
        f"{output_format}\n"
        "MINIMUM DETAIL RULE:\n"
        "- For non-summary questions, do not answer in one line.\n"
        "- Write at least 10 meaningful sentences.\n"
        "- Prefer depth, clarity, and concrete details from context.\n"
    )

    return f"{context_block}\n{question_block}\n{instructions}"


@dataclass
class GeminiClient:
    api_key: str
    model: str = "gemini-2.5-flash"
    vision_model: str = "gemini-2.5-pro"

    def __post_init__(self):
        self.client = genai.Client(api_key=self.api_key)

    @retry(wait=wait_exponential(multiplier=1, min=1, max=10), stop=stop_after_attempt(3))
    def answer(
        self,
        question: str,
        context: str,
        summary_mode: bool = False,
        image_inputs: list[dict] | None = None,
        enforce_grounding: bool = True,
    ) -> str:
        if not context or not context.strip():
            return "The answer is not available in the provided documents."

        user_prompt = build_prompt(question, context, summary_mode)
        contents = self._build_contents(user_prompt, image_inputs or [])
        selected_model = self.vision_model if image_inputs else self.model

        try:
            response = self.client.models.generate_content(
                model=selected_model,
                contents=contents,
            config=types.GenerateContentConfig(
                temperature=0.1,
                max_output_tokens=2200 if summary_mode else 1800,
                system_instruction=SYSTEM_PROMPT,
            ),
        )
        except Exception as exc:
            logger.error("Gemini client error (model=%s): %s", selected_model, exc, exc_info=True)
            return f"Gemini request failed: {exc}"

        text = self._extract_text(response)
        if not text:
            logger.debug("Empty response from Gemini: %s", response)
            return "The answer is not available in the provided documents."

        return self._post_process(text.strip(), context, enforce_grounding=enforce_grounding)

    def _build_contents(self, user_prompt: str, image_inputs: list[dict]) -> list:
        if not image_inputs:
            return [user_prompt]

        parts = [user_prompt]
        for image in image_inputs:
            raw = image.get("data")
            mime_type = image.get("mime_type", "image/png")
            if raw:
                parts.append(types.Part.from_bytes(data=raw, mime_type=mime_type))
        return parts

    def _extract_text(self, response) -> str:
        text = getattr(response, "text", None)
        if isinstance(text, str) and text.strip():
            return text

        parts = getattr(response, "parts", []) or []
        for part in parts:
            part_text = getattr(part, "text", None)
            if isinstance(part_text, str) and part_text.strip():
                return part_text

        return ""

    def _post_process(self, answer: str, context: str, enforce_grounding: bool = True) -> str:
        if not enforce_grounding:
            return answer
        context_words = set(context.lower().split())
        answer_words = answer.lower().split()
        if not answer_words:
            return "The answer is not available in the provided documents."
        overlap = sum(1 for word in answer_words if word in context_words)
        overlap_ratio = overlap / max(len(answer_words), 1)
        # Allow concise paraphrases while still blocking obvious hallucinations.
        if overlap < 2 and overlap_ratio < 0.03:
            return "The answer is not available in the provided documents."
        return answer
