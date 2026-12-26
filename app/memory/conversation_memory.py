"""
ACOT Conversation Memory

Maintains short-term conversational context for ACOT.

Responsibilities:
- Store recent conversation turns.
- Track active entities:
    city
    community
    sub-community
    project
    developer
- Track the latest candidate list returned by retrieval.
- Resolve follow-up references deterministically where safe:
    there
    here
    this community
    that community
    this project
    that project
    this one
    their
    them
    these projects
    those projects
    first / second / third
    1 and 2 / 2 and 3
- Rewrite follow-up questions into standalone questions when possible.
- Fall back to the LLM only when deterministic resolution is not safe.

Important:
This module does NOT retrieve data from PostgreSQL.
It only maintains and resolves conversational context.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional


class ConversationMemory:
    """
    Short-term conversational memory for ACOT.

    The memory is intentionally limited to the current conversation
    and a small number of recent turns.
    """

    MAX_TURNS = 8
    # Older turns keep only the buyer's own words, so a long chat still knows the budget or area stated at the start.
    MAX_EARLIER = 50
    KEEP_OPENING = 10
    _EARLIER_FIELDS = ("user_question", "buyer_statements", "information_source", "sales_search_scope")
    MAX_CANDIDATES = 20

    def __init__(self, llm_client=None):
        self.llm_client = llm_client

        # ---------------------------------------------------------
        # Conversation turns
        # ---------------------------------------------------------
        self.turns: List[Dict[str, Any]] = []
        # Layers 2 and 3 of the chat memory (app/memory/chat_digest.py): one line per older turn, and the
        # user's key facts; turn_total counts every turn of this chat, not only the recent window.
        self.older_turns: List[str] = []
        self.key_facts: Dict[str, Any] = {}
        self.turn_total = 0

        # ---------------------------------------------------------
        # Currently active entities
        #
        # ACOT hierarchy:
        #
        # city
        #   -> community
        #       -> sub-community
        #           -> project
        # ---------------------------------------------------------
        self.active_entities: Dict[str, Optional[str]] = {
            "city": None,
            "community": None,
            "sub_community": None,
            "project": None,
            "developer": None,
        }

        # ---------------------------------------------------------
        # Candidate records from the latest retrieval.
        #
        # Example:
        #
        # [
        #     {
        #         "name": "Samana Waves",
        #         "entity_type": "project"
        #     },
        #     {
        #         "name": "Azizi Ruby",
        #         "entity_type": "project"
        #     }
        # ]
        # ---------------------------------------------------------
        self.active_candidates: List[Dict[str, Any]] = []
        self.project_browse: Optional[Dict[str, Any]] = None

        # ---------------------------------------------------------
        # Last questions
        # ---------------------------------------------------------
        self.last_user_question: Optional[str] = None
        self.last_standalone_question: Optional[str] = None
        self.pending_place_choice: Optional[str] = None
        self.pending_project_choice: Optional[Dict[str, Any]] = None
        self.pending_project_sales: Optional[Dict[str, Any]] = None
        self.pending_project_comparison: Optional[Dict[str, Any]] = None
        self.pending_project_information: Optional[Dict[str, Any]] = None
        self.buyer_brief: Optional[Dict[str, Any]] = None
        self.buyer_context: Dict[str, Any] = {}
        self.finance_scenario: Optional[Dict[str, Any]] = None

        # Active task slots (place, beds, action…) — not sentence patterns.
        from app.memory.dialogue_state import empty_dialogue_state

        self.dialogue_state: Dict[str, Any] = empty_dialogue_state()
        # Kept in sync for older sales follow-up readers during Phase 1.
        self.sale_query: Optional[Dict[str, Any]] = None
        self.transaction_names: Optional[str] = None
        self.transaction_offset: int = 0
        # Project names from the last sales_list answer ("developer of these").
        self.last_sale_projects: List[Dict[str, Any]] = []

    # =============================================================
    # DIALOGUE STATE
    # =============================================================

    def get_dialogue_state(self) -> Dict[str, Any]:
        from app.memory.dialogue_state import normalize_dialogue_state

        return normalize_dialogue_state(self.dialogue_state)

    def set_dialogue_state(self, state: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        from app.memory.dialogue_state import (
            normalize_dialogue_state,
            sale_filters_from_state,
        )

        self.dialogue_state = normalize_dialogue_state(state)
        self.sale_query = sale_filters_from_state(self.dialogue_state)
        return dict(self.dialogue_state)

    def patch_dialogue_state(self, updates: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        from app.memory.dialogue_state import (
            patch_dialogue_state,
            sale_filters_from_state,
        )

        self.dialogue_state = patch_dialogue_state(self.dialogue_state, updates)
        self.sale_query = sale_filters_from_state(self.dialogue_state)
        return dict(self.dialogue_state)

    # =============================================================
    # BASIC HELPERS
    # =============================================================

    @staticmethod
    def _clean(value: Any) -> Optional[str]:
        """
        Convert a value into a clean string.

        Returns None for empty values.
        """
        if value is None:
            return None

        value = str(value).strip()

        if not value:
            return None

        return value

    @staticmethod
    def _normalise(value: Any) -> str:
        """
        Normalise text for comparisons.
        """
        value = ConversationMemory._clean(value)

        if not value:
            return ""

        value = value.lower()
        value = re.sub(r"\s+", " ", value)

        return value.strip()

    @staticmethod
    def _get_name(item: Any) -> Optional[str]:
        """
        Safely extract a candidate name.
        """
        if isinstance(item, dict):
            name = (
                item.get("name")
                or item.get("title")
                or item.get("project_name")
                or item.get("community_name")
                or item.get("sub_community_name")
            )

            return ConversationMemory._clean(name)

        if isinstance(item, str):
            return ConversationMemory._clean(item)

        return None

    # =============================================================
    # CONTEXT
    # =============================================================

    def context(self) -> Dict[str, Any]:
        """
        Return the current conversation context.

        This object is passed to the planner/retriever.
        """
        return {
            "active_entities": dict(self.active_entities),
            "active_candidates": list(self.active_candidates),
            "recent_turns": list(self.turns[-self.MAX_TURNS :]),
            "last_user_question": self.last_user_question,
            "last_standalone_question": self.last_standalone_question,
            "dialogue_state": self.get_dialogue_state(),
        }

    # =============================================================
    # ACTIVE ENTITY MANAGEMENT
    # =============================================================

    def _set_entity(
        self,
        entity_type: str,
        value: Any,
    ) -> None:
        """
        Safely update one active entity.
        """
        if entity_type not in self.active_entities:
            return

        cleaned = self._clean(value)

        if cleaned:
            self.active_entities[entity_type] = cleaned

    def _set_active_entities_from_resolved(
        self,
        resolved_entity: Optional[Dict[str, Any]],
    ) -> None:
        """
        Update active entities from a resolved entity object.

        Supports objects/dicts commonly returned by the resolver.
        """

        if not resolved_entity:
            return

        # ---------------------------------------------------------
        # Support both dict and object-style resolved entities.
        # ---------------------------------------------------------
        if isinstance(resolved_entity, dict):
            entity_type = (
                resolved_entity.get("entity_type")
                or resolved_entity.get("type")
            )

            name = (
                resolved_entity.get("name")
                or resolved_entity.get("entity_name")
            )

            city = resolved_entity.get("city")
            community = resolved_entity.get("community")
            sub_community = (
                resolved_entity.get("sub_community")
                or resolved_entity.get("subcommunity")
            )
            developer = resolved_entity.get("developer")

        else:
            entity_type = getattr(
                resolved_entity,
                "entity_type",
                None,
            )

            name = getattr(
                resolved_entity,
                "name",
                None,
            )

            city = getattr(
                resolved_entity,
                "city",
                None,
            )

            community = getattr(
                resolved_entity,
                "community",
                None,
            )

            sub_community = getattr(
                resolved_entity,
                "sub_community",
                None,
            )

            developer = getattr(
                resolved_entity,
                "developer",
                None,
            )

        entity_type = self._normalise(entity_type)

        # ---------------------------------------------------------
        # First use explicit values returned by the resolver.
        # ---------------------------------------------------------
        self._set_entity("city", city)
        self._set_entity("community", community)
        self._set_entity("sub_community", sub_community)
        self._set_entity("developer", developer)

        # ---------------------------------------------------------
        # Then use entity type + name.
        # ---------------------------------------------------------
        if name:
            if entity_type in {
                "city",
                "community",
                "sub_community",
                "project",
                "developer",
            }:
                self._set_entity(entity_type, name)

    # =============================================================
    # FOLLOW-UP DETECTION
    # =============================================================

    def _looks_like_follow_up(
        self,
        question: str,
    ) -> bool:
        """
        Determine whether a question probably depends on
        previous conversation context.

        This is intentionally broad because the method only decides
        whether contextual rewriting should be attempted.
        It does NOT itself decide what the reference means.
        """

        question = (question or "").strip()

        if not question:
            return False

        from app.answers.intent_route import is_show_more

        if is_show_more(question):
            return True

        q_lower = question.lower()

        # ---------------------------------------------------------
        # Explicit conversational phrases.
        # ---------------------------------------------------------
        follow_up_phrases = [
            "what about",
            "how about",
            "show me more",
            "show more",
            "tell me more",
            "more details",
            "more information",
            "more options",
            "more projects",
            "more properties",
            "more of these",
            "more of those",
            "give me more",
            "the project",
            "the projects",
            "the property",
            "the properties",
            "the community",
            "the communities",
            "the developer",
            "the one",
            "the two",
            "which one",
            "which ones",
            "which of them",
            "compare them",
            "compare these",
            "compare those",
            "compare the two",
            "prices",
            "price",
            "how much",
            "how many",
            "their price",
            "their prices",
            "their amenities",
            "their features",
            "their details",
            "available there",
            "available here",
        ]

        for phrase in follow_up_phrases:
            if phrase in q_lower:
                return True

        # Numbers that are quantities, not references to an earlier answer:
        # "10 1-bedroom apartments", "one bedroom", "under 2 million", "3 villas".
        # Without this, every such question counted as a follow-up and was sent to
        # the rewrite model, which could change it ("1-bedroom" -> "one-bedroom").
        q_lower = re.sub(r"\b(one|two|three|four|five|six)[\s-]+bed", r"1 bed", q_lower)
        q_lower = re.sub(r"\b(?:want|need|show me|give me|list|find|top|any)\s+\d+\b", " ", q_lower)
        q_lower = re.sub(
            r"\b\d+(?:[.,]\d+)?\s*-?\s*(?:bed(?:room)?s?|br|bhk|bath(?:room)?s?|sq\s?ft|aed|"
            r"million|mn|m|k|%|years?|apartments?|villas?|townhouses?|studios?|flats?|"
            r"penthouses?|duplex(?:es)?|projects?|properties|options|listings?)\b",
            " ",
            q_lower,
        )

        # ---------------------------------------------------------
        # Location/context references.
        #
        # Added explicitly:
        #   there
        #   here
        # ---------------------------------------------------------
        contextual_words = [
            "there",
            "here",
            "this",
            "that",
            "these",
            "those",
            "it",
            "they",
            "them",
            "their",
            "theirs",
            "its",
            "one",
        ]

        for word in contextual_words:
            if re.search(
                rf"\b{re.escape(word)}\b",
                q_lower,
            ):
                return True

        # ---------------------------------------------------------
        # Numeric references:
        #
        # 1
        # 2
        # 1 and 2
        # 2 and 3
        # ---------------------------------------------------------
        if re.search(r"\b\d+\b", q_lower):
            return True

        # ---------------------------------------------------------
        # Ordinal references.
        # ---------------------------------------------------------
        ordinal_words = [
            "first",
            "second",
            "third",
            "fourth",
            "fifth",
            "sixth",
            "seventh",
            "eighth",
            "ninth",
            "tenth",
        ]

        for word in ordinal_words:
            if re.search(
                rf"\b{re.escape(word)}\b",
                q_lower,
            ):
                return True

        # ---------------------------------------------------------
        # Question starters often used for contextual questions.
        # ---------------------------------------------------------
        question_starters = [
            "which",
            "what",
            "how much",
            "how many",
            "where",
            "when",
            "why",
        ]

        for starter in question_starters:
            if q_lower.startswith(starter):
                return True

        return False

    # =============================================================
    # CANDIDATE HELPERS
    # =============================================================

    def _candidate_names(self) -> List[str]:
        """
        Return clean candidate names while preserving order.
        """
        names: List[str] = []
        seen = set()

        for item in self.active_candidates:
            name = self._get_name(item)

            if not name:
                continue

            key = self._normalise(name)

            if key in seen:
                continue

            seen.add(key)
            names.append(name)

        return names

    # =============================================================
    # NUMERIC / ORDINAL REFERENCE HELPERS
    # =============================================================

    @staticmethod
    def _ordinal_to_number(word: str) -> Optional[int]:
        mapping = {
            "first": 1,
            "second": 2,
            "third": 3,
            "fourth": 4,
            "fifth": 5,
            "sixth": 6,
            "seventh": 7,
            "eighth": 8,
            "ninth": 9,
            "tenth": 10,
        }

        return mapping.get(
            ConversationMemory._normalise(word)
        )

    def _extract_numeric_pair(
        self,
        question: str,
    ) -> Optional[List[int]]:
        """
        Extract numeric references such as:

            1 and 2
            2 and 3
            1, 2
        """

        # Only "1 and 2", "1, 2", "1 & 2", "1 vs 2" are references to two items on screen.
        # "10 1-bedroom apartments", "2 bed 3 bath", "3 villas under 5 million" are not:
        # there the numbers are counts, bedrooms or prices, and rewriting them into
        # project names ("Samana South Haven 2") wrecks the question.
        pair = re.search(
            r"\b(\d{1,3})\s*(?:,|&|and|vs\.?|versus)\s*(\d{1,3})\b"
            r"(?!\s*-?\s*(?:bed|bedroom|bedrooms|br|bhk|bath|sqft|sq|aed|million|mn|m|k|%|year|years|floor)\b)",
            question or "",
            flags=re.IGNORECASE,
        )

        if not pair:
            return None

        return [int(pair.group(1)), int(pair.group(2))]

    def _extract_ordinal_pair(
        self,
        question: str,
    ) -> Optional[List[int]]:
        """
        Extract ordinal references such as:

            first and second
            second and third
        """

        pattern = (
            r"\b(first|second|third|fourth|fifth|"
            r"sixth|seventh|eighth|ninth|tenth)\b"
        )

        matches = re.findall(
            pattern,
            question or "",
            flags=re.IGNORECASE,
        )

        if len(matches) < 2:
            return None

        values: List[int] = []

        for match in matches[:2]:
            number = self._ordinal_to_number(match)

            if number is None:
                return None

            values.append(number)

        return values

    def _resolve_candidate_positions(
        self,
        positions: Optional[List[int]],
    ) -> List[str]:
        """
        Convert 1-based candidate positions into names.
        """
        if not positions:
            return []

        names = self._candidate_names()

        resolved: List[str] = []

        for position in positions:
            index = position - 1

            if index < 0 or index >= len(names):
                return []

            resolved.append(names[index])

        return resolved

    # =============================================================
    # NUMERIC / ORDINAL CANDIDATE REWRITING
    # =============================================================

    def _rewrite_candidate_reference(
        self,
        question: str,
    ) -> Optional[str]:
        """
        Resolve numeric and ordinal candidate references.

        Examples:

            "Compare 1 and 2"
                ->
            'Compare "Samana Waves" and "Azizi Ruby"'

            "Compare the second and third projects"
                ->
            'Compare "Azizi Ruby" and "Dawn by Binghatti"'
        """

        if not self.active_candidates:
            return None

        original = (question or "").strip()

        if not original:
            return None

        # ---------------------------------------------------------
        # Numeric pair.
        # ---------------------------------------------------------
        positions = self._extract_numeric_pair(
            original
        )

        if positions:
            names = self._resolve_candidate_positions(
                positions
            )

            if names:
                rewritten = original

                # Replace the exact numeric values only.
                for number, name in zip(
                    positions,
                    names,
                ):
                    rewritten = re.sub(
                        rf"\b{number}\b",
                        f'"{name}"',
                        rewritten,
                        count=1,
                    )

                if rewritten != original:
                    return rewritten

        # ---------------------------------------------------------
        # Ordinal pair.
        # ---------------------------------------------------------
        positions = self._extract_ordinal_pair(
            original
        )

        if positions:
            names = self._resolve_candidate_positions(
                positions
            )

            if names:
                rewritten = original

                ordinal_words = {
                    1: "first",
                    2: "second",
                    3: "third",
                    4: "fourth",
                    5: "fifth",
                    6: "sixth",
                    7: "seventh",
                    8: "eighth",
                    9: "ninth",
                    10: "tenth",
                }

                for position, name in zip(
                    positions,
                    names,
                ):
                    ordinal = ordinal_words.get(
                        position
                    )

                    if not ordinal:
                        continue

                    rewritten = re.sub(
                        rf"\b{ordinal}\b",
                        f'"{name}"',
                        rewritten,
                        count=1,
                        flags=re.IGNORECASE,
                    )

                if rewritten != original:
                    return rewritten

        # ---------------------------------------------------------
        # One ordinal: "the first one", "price of the second project".
        # Resolved here, from the list that was on screen, instead of by
        # the rewrite model, which turned "the first one" into
        # "the first 1-bedroom apartment".
        # ---------------------------------------------------------
        single = re.search(
            r"\b(?:the\s+)?(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth)"
            r"(?!\s+(?:time|floor|payment|year|home|buyer|installment|phase|quarter|class|month|handover|bedroom))"
            r"(?:\s+(?:one|project|property|option|listing|apartment|villa|townhouse))?\b",
            original,
            flags=re.IGNORECASE,
        )

        if single:
            names = self._resolve_candidate_positions(
                [self._ordinal_to_number(single.group(1))]
            )

            if names:
                rewritten = (
                    original[: single.start()]
                    + f'"{names[0]}"'
                    + original[single.end():]
                )
                return rewritten

        return None

    # =============================================================
    # CONTEXT REFERENCE REWRITING
    # =============================================================

    def _rewrite_context_reference(
        self,
        question: str,
    ) -> Optional[str]:
        """
        Resolve safe conversational references without using Gemini.

        This is important for ACOT because simple references such as
        "there" do not require semantic reasoning.

        Examples:

            What projects are available there?
                ->
            What projects are available in Jumeirah Village Circle?

            Tell me more about this community.
                ->
            Tell me more about Jumeirah Village Circle.

            Tell me more about this project.
                ->
            Tell me more about Samana Waves.

            What are their prices?
                ->
            What are the prices of "Samana Waves" and "Azizi Ruby"?
            (only when exactly two active candidates exist)
        """

        original = (question or "").strip()

        if not original:
            return None

        q_lower = original.lower()

        # =========================================================
        # 1. "there" / "here"
        #
        # For location references, use the parent community first.
        #
        # This matches the actual ACOT database relationship:
        #
        # projects.community -> communities.name
        #
        # Therefore:
        #
        # "What projects are available there?"
        #
        # should resolve to:
        #
        # "What projects are available in Jumeirah Village Circle?"
        # =========================================================

        location = (
            self.active_entities.get("community")
            or self.active_entities.get("sub_community")
            or self.active_entities.get("city")
        )

        if location and re.search(
            r"\b(?:there|here)\b",
            q_lower,
        ):
            rewritten = re.sub(
                r"\b(?:there|here)\b",
                f"in {location}",
                original,
                count=1,
                flags=re.IGNORECASE,
            )

            if rewritten != original:
                return rewritten

        # =========================================================
        # 2. "this community" / "that community"
        # =========================================================

        community = self.active_entities.get(
            "community"
        )

        if community and re.search(
            r"\b(?:this|that)\s+community\b",
            q_lower,
        ):
            rewritten = re.sub(
                r"\b(?:this|that)\s+community\b",
                community,
                original,
                count=1,
                flags=re.IGNORECASE,
            )

            if rewritten != original:
                return rewritten

        # =========================================================
        # 3. "this sub-community" / "that sub-community"
        # =========================================================

        sub_community = self.active_entities.get(
            "sub_community"
        )

        if sub_community and re.search(
            r"\b(?:this|that)\s+sub[-\s]?community\b",
            q_lower,
        ):
            rewritten = re.sub(
                r"\b(?:this|that)\s+sub[-\s]?community\b",
                sub_community,
                original,
                count=1,
                flags=re.IGNORECASE,
            )

            if rewritten != original:
                return rewritten

        # =========================================================
        # 4. "this project" / "that project"
        # =========================================================

        project = self.active_entities.get(
            "project"
        )

        if project and re.search(
            r"\b(?:this|that)\s+project\b",
            q_lower,
        ):
            rewritten = re.sub(
                r"\b(?:this|that)\s+project\b",
                project,
                original,
                count=1,
                flags=re.IGNORECASE,
            )

            if rewritten != original:
                return rewritten

        # =========================================================
        # 5. "this one" / "that one"
        #
        # Safe only when exactly one project is active.
        # =========================================================

        if project and re.search(
            r"\b(?:this|that)\s+one\b",
            q_lower,
        ):
            rewritten = re.sub(
                r"\b(?:this|that)\s+one\b",
                project,
                original,
                count=1,
                flags=re.IGNORECASE,
            )

            if rewritten != original:
                return rewritten

        # =========================================================
        # 6. "their" / "them"
        #
        # Resolve against ALL active candidates.
        # Example:
        #   "What are their prices?"
        # becomes a question about every project in the
        # latest verified result set.
        # =========================================================

        candidate_names = self._candidate_names()

        if (
            candidate_names
            and re.search(
                r"\b(?:their|them)\b",
                q_lower,
            )
        ):
            names = ", ".join(
                f'"{name}"'
                for name in candidate_names
            )

            if re.search(
                r"\b(?:starting\s+prices?|prices?|cost)\b",
                q_lower,
            ):
                return (
                    f"What are the starting prices for {names}?"
                )

            if re.search(r"\bhandover\b", q_lower):
                return (
                    f"What are the handover dates for {names}?"
                )

            if re.search(r"\bbedrooms?\b", q_lower):
                return (
                    f"What bedroom options are available for {names}?"
                )

            if re.search(r"\bdevelopers?\b", q_lower):
                return (
                    f"Who are the developers of {names}?"
                )

            rewritten = re.sub(
                r"\b(?:their|them)\b",
                names,
                original,
                count=1,
                flags=re.IGNORECASE,
            )

            if rewritten != original:
                return rewritten

        # =========================================================
        # 7. "these projects" / "those projects"
        #
        # Resolve against the full verified candidate list.
        # =========================================================

        if (
            candidate_names
            and re.search(
                r"\b(?:these|those)\s+projects\b",
                q_lower,
            )
        ):
            names = ", ".join(
                f'"{name}"'
                for name in candidate_names
            )

            rewritten = re.sub(
                r"\b(?:these|those)\s+projects\b",
                names,
                original,
                count=1,
                flags=re.IGNORECASE,
            )

            if rewritten != original:
                return rewritten

        return None

    # =============================================================
    # QUESTION REWRITING
    # =============================================================

    async def rewrite_question(
        self,
        question: str,
    ) -> str:
        """
        Convert a conversational follow-up into a standalone question.

        Processing order:

        1. Return original for first question.
        2. Detect whether this is a follow-up.
        3. Resolve numeric/ordinal references.
        4. Resolve deterministic context references.
        5. Only then call Gemini if necessary.

        This order reduces unnecessary Gemini usage.
        """

        original = (question or "").strip()

        if not original:
            return original

        # ---------------------------------------------------------
        # First user question has no previous context.
        # ---------------------------------------------------------
        if not self.turns:
            return original

        # ---------------------------------------------------------
        # If this does not look contextual, keep it unchanged.
        # ---------------------------------------------------------
        if not self._looks_like_follow_up(
            original
        ):
            return original

        # ---------------------------------------------------------
        # STEP 1:
        # Numeric / ordinal references.
        #
        # Example:
        # "compare 1 and 2"
        # ---------------------------------------------------------
        deterministic = self._rewrite_candidate_reference(
            original
        )

        if deterministic:
            return deterministic

        # ---------------------------------------------------------
        # STEP 2:
        # Deterministic conversational references.
        #
        # Examples:
        #
        # "there"
        # "here"
        # "this community"
        # "this project"
        # "their prices"
        # ---------------------------------------------------------
        context_reference = self._rewrite_context_reference(
            original
        )

        if context_reference:
            return context_reference

        # ---------------------------------------------------------
        # STEP 3:
        # No LLM available.
        # ---------------------------------------------------------
        if self.llm_client is None:
            return original

        # ---------------------------------------------------------
        # STEP 4:
        # LLM fallback.
        #
        # Only use Gemini when deterministic resolution is not
        # sufficient.
        # ---------------------------------------------------------

        active_entities = {
            key: value
            for key, value in self.active_entities.items()
            if value
        }

        candidate_names = self._candidate_names()

        recent_turns = self.turns[
            -self.MAX_TURNS :
        ]

        conversation_lines = []

        for turn in recent_turns:
            user_question = turn.get(
                "user_question"
            )

            standalone_question = turn.get(
                "standalone_question"
            )

            if user_question:
                conversation_lines.append(
                    f"User: {user_question}"
                )

            if standalone_question:
                conversation_lines.append(
                    f"Resolved: {standalone_question}"
                )

        conversation_text = "\n".join(
            conversation_lines
        )

        prompt = f"""
You are the conversation-reference resolver for ACOT,
an AI-powered Dubai real estate intelligence system.

Rewrite the user's latest question into a standalone question.

Use ONLY the information present in the conversation context.

Current active entities:
{active_entities}

Current candidate entities:
{candidate_names}

Recent conversation:
{conversation_text}

Latest user question:
{original}

Rules:

1. Preserve the user's original intent.
2. Resolve references such as:
   - it
   - this
   - that
   - these
   - those
   - there
   - here
   - they
   - them
   - their
   - the project
   - the property
   - the community
   - which one
   - the first one
   - the second one
   - numeric references such as 1 and 2
3. Do not invent entities.
4. Do not introduce information that is not in the context.
5. If the reference is ambiguous, preserve the question rather than guessing.
6. Keep the rewritten question concise.
7. Return ONLY the rewritten question.
"""

        try:
            rewritten = await self.llm_client.generate(
                prompt
            )

            rewritten = self._clean(
                rewritten
            )

            if rewritten:
                return rewritten

        except Exception:
            # Conversation rewriting must never break the
            # main ACOT retrieval flow.
            pass

        return original

    # =============================================================
    # CANDIDATE EXTRACTION
    # =============================================================

    @staticmethod
    def _compact_listing(item: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Keep the fields needed to compare a shown listing later."""

        title = ConversationMemory._clean(
            item.get("title") or item.get("name")
        )
        if not title:
            return None

        bedrooms = item.get("bedrooms")
        beds = item.get("beds")
        if beds is None and isinstance(bedrooms, dict):
            beds = bedrooms.get("min")

        size = item.get("size_sqft")
        if isinstance(size, dict):
            size = size.get("min") if size.get("min") is not None else size.get("max")

        baths = item.get("baths")
        if baths is None:
            baths = item.get("bathrooms")

        property_type = item.get("property_type")
        if not property_type:
            types = item.get("property_types") or []
            if isinstance(types, str):
                property_type = types
            elif isinstance(types, list):
                property_type = next((value for value in types if value), None)

        cover = item.get("cover_photo")
        photos = item.get("photos")
        if not cover and isinstance(photos, list) and photos:
            cover = photos[0]

        return {
            "name": title,
            "title": title,
            "entity_type": "listing",
            "listing_id": item.get("listing_id") or item.get("id"),
            "price_aed": (
                item.get("price_aed")
                if item.get("price_aed") is not None
                else item.get("price")
            ),
            "rent_frequency": item.get("rent_frequency"),
            "beds": beds,
            "baths": baths,
            "property_type": property_type,
            "size_sqft": size,
            "cover_photo": cover,
            "url": item.get("url") or item.get("property_finder_url"),
            "community": item.get("community"),
            "sub_community": item.get("sub_community"),
        }

    def _extract_candidates(
        self,
        retrieval_result: Optional[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        Extract candidate entities from a retrieval result.

        Candidate priority:

            projects
            communities
            sub_communities

        This preserves the current ACOT behavior where a project
        result set becomes the active candidate set.
        """

        if not retrieval_result:
            return []

        candidates: List[Dict[str, Any]] = []

        # ---------------------------------------------------------
        # Helper for adding candidate objects.
        # ---------------------------------------------------------
        def add_candidates(
            items: Any,
            entity_type: str,
        ) -> None:

            if not isinstance(items, list):
                return

            for item in items:
                if isinstance(item, dict):
                    name = self._get_name(item)

                    if not name:
                        continue

                    candidate = dict(item)

                    candidate.setdefault(
                        "name",
                        name,
                    )

                    candidate.setdefault(
                        "entity_type",
                        entity_type,
                    )

                    candidates.append(
                        candidate
                    )

                elif isinstance(item, str):
                    name = self._clean(item)

                    if not name:
                        continue

                    candidates.append(
                        {
                            "name": name,
                            "entity_type": entity_type,
                        }
                    )

        # ---------------------------------------------------------
        # Structured result locations.
        # ---------------------------------------------------------
        structured_data = retrieval_result.get(
            "structured_data"
        )

        if not isinstance(
            structured_data,
            dict,
        ):
            structured_data = {}

        # ---------------------------------------------------------
        # Preserve project priority.
        # ---------------------------------------------------------
        projects = (
            retrieval_result.get("projects")
            or structured_data.get("projects")
        )

        communities = (
            retrieval_result.get("communities")
            or structured_data.get("communities")
            or structured_data.get("community")
            or retrieval_result.get("community")
        )

        sub_communities = (
            retrieval_result.get("sub_communities")
            or structured_data.get(
                "sub_communities"
            )
        )

        if projects:
            add_candidates(
                projects,
                "project",
            )

        # Keep communities too when both are shown (family-area turns need
        # community names in memory so "show me more" can skip them).
        if communities:
            add_candidates(
                communities,
                "community",
            )

        if candidates:
            return candidates[
                : self.MAX_CANDIDATES
            ]

        if sub_communities:
            add_candidates(
                sub_communities,
                "sub_community",
            )

            if candidates:
                return candidates[
                    : self.MAX_CANDIDATES
                ]

        listings = (
            retrieval_result.get("listings")
            or structured_data.get("listings")
        )
        if listings:
            add_candidates(
                [
                    item
                    for item in (
                        self._compact_listing(row)
                        for row in listings
                        if isinstance(row, dict)
                    )
                    if item
                ],
                "listing",
            )

        return candidates[
            : self.MAX_CANDIDATES
        ]

    # =============================================================
    # UPDATE MEMORY
    # =============================================================

    def update(
        self,
        user_question: Optional[str] = None,
        standalone_question: Optional[str] = None,
        retrieval_result: Optional[Dict[str, Any]] = None,
        answer: Optional[str] = None,
        question_type: Optional[str] = None,
        question: Optional[str] = None,
    ) -> None:
        """
        Update memory after an ACOT question has been processed.
        """

        # run.py calls this argument user_question.
        # Keep question as a small backward-compatible alias.
        if user_question is None:
            user_question = question

        user_question = (
            user_question or ""
        ).strip()

        standalone_question = (
            standalone_question
            or user_question
        ).strip()

        # ---------------------------------------------------------
        # Update last-question state.
        # ---------------------------------------------------------
        self.last_user_question = user_question
        self.last_standalone_question = (
            standalone_question
        )
        if self.pending_project_information and self.pending_project_information["question"] != user_question:
            self.pending_project_information = None

        # ---------------------------------------------------------
        # Resolve active entity.
        # ---------------------------------------------------------
        resolved_entity = None

        if retrieval_result:
            resolved_entity = retrieval_result.get(
                "resolved_entity"
            )

            if resolved_entity:
                self._set_active_entities_from_resolved(
                    resolved_entity
                )

        # ---------------------------------------------------------
        # Some retrievers expose entity information directly.
        # ---------------------------------------------------------
        if retrieval_result:
            self._set_entity(
                "city",
                retrieval_result.get(
                    "city_name"
                ),
            )

            self._set_entity(
                "community",
                retrieval_result.get(
                    "community_name"
                ),
            )

            self._set_entity(
                "sub_community",
                retrieval_result.get(
                    "sub_community_name"
                ),
            )

            self._set_entity(
                "project",
                retrieval_result.get(
                    "project_name"
                ),
            )

            self._set_entity(
                "developer",
                retrieval_result.get(
                    "developer_name"
                ),
            )

        # ---------------------------------------------------------
        # Extract candidates from the latest result.
        # ---------------------------------------------------------
        # Keep the previously verified multi-project candidate list when
        # the user asks about ONE project that is already inside that list.
        # Example:
        #   1) Show me the projects in Jumeirah Village
        #   2) What is the handover date of Azizi Ruby?
        #   3) Which of these have 2 bedroom options?
        #
        # In step 2, the active entity should become Azizi Ruby, but the
        # candidate list must remain the original project list so that
        # "which of these" still refers to all previously shown projects.
        candidates = self._extract_candidates(
            retrieval_result
        )

        # A new catalog page replaces the visible selection. A detail answer
        # about one of those projects must still preserve the whole shortlist.
        catalog_page = (retrieval_result or {}).get("_catalog_page")
        if catalog_page:
            self.active_candidates = []
            self.active_entities.update(
                community=None, sub_community=None, project=None, developer=None,
            )

        previous_candidates = list(
            self.active_candidates or []
        )

        preserve_previous_project_list = False
        preserve_previous_listing_list = False

        if (
            previous_candidates
            and len(previous_candidates) > 1
            and len(candidates) == 1
        ):
            only_candidate = candidates[0]

            candidate_type = self._normalise(
                only_candidate.get("entity_type")
            )

            candidate_name = self._get_name(
                only_candidate
            )

            if candidate_type == "project" and candidate_name:
                searchable_question = " ".join(
                    [
                        str(user_question or ""),
                        str(standalone_question or ""),
                    ]
                ).lower()

                previous_project_names = {
                    self._get_name(item).strip().lower()
                    for item in previous_candidates
                    if isinstance(item, dict)
                    and self._normalise(
                        item.get("entity_type")
                    ) == "project"
                    and self._get_name(item)
                }

                # Preserve only when the single project is explicitly
                # selected from the previous candidate list.
                preserve_previous_project_list = (
                    candidate_name.strip().lower()
                    in previous_project_names
                    and candidate_name.strip().lower()
                    in searchable_question
                )

        # Comparing "first two" / ranking a subset returns fewer rows.
        # Keep the full shortlist so "compare all" / "which of these" still works.
        if (
            previous_candidates
            and candidates
            and len(previous_candidates) > len(candidates)
            and len(candidates) >= 1
        ):
            previous_listings = [
                item
                for item in previous_candidates
                if isinstance(item, dict)
                and self._normalise(item.get("entity_type")) == "listing"
                and self._get_name(item)
            ]
            new_listings = [
                item
                for item in candidates
                if isinstance(item, dict)
                and self._normalise(item.get("entity_type")) == "listing"
                and self._get_name(item)
            ]
            if (
                len(previous_listings) == len(previous_candidates)
                and len(new_listings) == len(candidates)
                and len(previous_listings) > len(new_listings)
            ):
                previous_keys = {
                    self._normalise(self._get_name(item))
                    for item in previous_listings
                }
                preserve_previous_listing_list = all(
                    self._normalise(self._get_name(item)) in previous_keys
                    for item in new_listings
                )

            previous_projects = [
                item
                for item in previous_candidates
                if isinstance(item, dict)
                and self._normalise(item.get("entity_type")) == "project"
                and self._get_name(item)
            ]
            new_projects = [
                item
                for item in candidates
                if isinstance(item, dict)
                and self._normalise(item.get("entity_type")) == "project"
                and self._get_name(item)
            ]
            if (
                len(previous_projects) > len(new_projects) >= 1
                and len(new_projects) == len(candidates)
            ):
                previous_keys = {
                    self._normalise(self._get_name(item))
                    for item in previous_projects
                }
                if all(
                    self._normalise(self._get_name(item)) in previous_keys
                    for item in new_projects
                ):
                    preserve_previous_project_list = True

        if candidates:
            if (
                not preserve_previous_project_list
                and not preserve_previous_listing_list
            ):
                self.active_candidates = candidates
            # Otherwise keep the previous shortlist intact.

        # ---------------------------------------------------------
        # If there is exactly one project, make it the active
        # project and inherit its parent context where available.
        # ---------------------------------------------------------
        project_candidates = [
            item
            for item in candidates
            if self._normalise(
                item.get("entity_type")
            ) == "project"
        ]

        if len(project_candidates) == 1:
            project = project_candidates[0]

            project_name = self._get_name(
                project
            )

            self._set_entity(
                "project",
                project_name,
            )

            # -----------------------------------------------------
            # Actual ACOT projects contain these fields.
            # -----------------------------------------------------
            self._set_entity(
                "community",
                project.get("community"),
            )

            self._set_entity(
                "sub_community",
                project.get(
                    "sub_community"
                ),
            )

            self._set_entity(
                "city",
                project.get("city"),
            )

            self._set_entity(
                "developer",
                project.get(
                    "developer_name"
                ),
            )

        # ---------------------------------------------------------
        # If exactly one community is returned, make it active.
        # ---------------------------------------------------------
        community_candidates = [
            item
            for item in candidates
            if self._normalise(
                item.get("entity_type")
            ) == "community"
        ]

        if len(community_candidates) == 1:
            community = community_candidates[0]

            self._set_entity(
                "community",
                self._get_name(
                    community
                ),
            )

            self._set_entity(
                "city",
                community.get("city"),
            )

        # ---------------------------------------------------------
        # If exactly one sub-community is returned, make it active.
        # ---------------------------------------------------------
        sub_candidates = [
            item
            for item in candidates
            if self._normalise(
                item.get("entity_type")
            ) == "sub_community"
        ]

        if len(sub_candidates) == 1:
            sub_community = sub_candidates[0]

            self._set_entity(
                "sub_community",
                self._get_name(
                    sub_community
                ),
            )

            self._set_entity(
                "community",
                sub_community.get(
                    "community"
                ),
            )

            self._set_entity(
                "city",
                sub_community.get(
                    "city"
                ),
            )

        if catalog_page:
            # A page can contain only one of several requested communities.
            # Keep the search scope independent of the rows on this page.
            state = self.get_dialogue_state()
            areas = state.get("catalog_areas") or ()
            if len(areas) > 1:
                self.active_entities.update(community=None, sub_community=None)
            else:
                place = areas[0][0] if areas else state.get("place")
                if place and place.casefold() != "dubai":
                    self._set_entity("community", place)

        # A named sale lookup can switch buildings without returning a project
        # card. Commit its verified identity before taking the turn snapshot.
        sale_scope = (retrieval_result or {}).get("_sales_search_scope") or {}
        sale_key, sale_name = sale_scope.get("sale_project_key"), sale_scope.get("place")
        identity = (retrieval_result or {}).get("_project_identity")
        if identity:
            sale_key, sale_name = None, None
            if not (retrieval_result.get("structured_data") or {}).get("projects"):
                sale_key, sale_name = identity.get("verified_sale_key"), identity.get("name")
        if sale_key and sale_name:
            self.active_entities["project"] = sale_name
            if len(self.active_candidates) == 1:
                previous = self.active_candidates[0]
                previous_key = previous.get("verified_sale_key")
                changed = (previous_key != sale_key if previous_key else
                           str(previous.get("name") or "").casefold() != sale_name.casefold())
                if previous.get("entity_type", "project") == "project" and changed:
                    self.active_candidates = [{"entity_type": "project", "name": sale_name,
                                               "verified_sale_key": sale_key}]
                    for field in ("community", "sub_community", "developer"):
                        self.active_entities[field] = None

        # ---------------------------------------------------------
        # Store conversation turn.
        # ---------------------------------------------------------
        turn = {
            "user_question": user_question,
            "standalone_question": (
                standalone_question
            ),
            "answer": answer,
            "question_type": question_type,
            "active_entities": dict(
                self.active_entities
            ),
            "candidate_names": self._candidate_names(),
        }
        if retrieval_result:
            if information_source := retrieval_result.get("_information_source"):
                turn["information_source"] = information_source
            if buyer_statements := retrieval_result.get("_buyer_statements"):
                turn["buyer_statements"] = buyer_statements
            if intent_attempt := retrieval_result.get("_intent_attempt"):
                turn["intent_attempt"] = intent_attempt
            if project_identity := retrieval_result.get("_project_identity"):
                turn["project_identity"] = dict(project_identity)
                previous_sale_key = self.dialogue_state.get("sale_project_key")
                if previous_sale_key and previous_sale_key != project_identity.get("verified_sale_key"):
                    self.set_dialogue_state({"action": "general"})
                    self.last_sale_projects = []
            if sales_scope := retrieval_result.get("_sales_search_scope"):
                turn["sales_search_scope"] = sales_scope
            if sale_projects := retrieval_result.get("_displayed_sale_projects"):
                turn["displayed_sale_projects"] = sale_projects
            if shown_agents := retrieval_result.get("_displayed_agents"):
                # The agent cards shown this turn, so "their BRN" or "the second agent" can be answered next.
                turn["displayed_agents"] = [dict(row) for row in shown_agents]
            if ranked_area := retrieval_result.get("_dld_ranked_area"):
                turn["dld_ranked_area"] = ranked_area
            if comparison := retrieval_result.get("_project_market_comparison"):
                turn["project_market_comparison"] = comparison
            verified_group = retrieval_result.get("_verified_project_group")
            if verified_group:
                self.active_candidates = [dict(row) for row in verified_group]
                for field in ("project", "sub_community", "developer"):
                    self.active_entities[field] = None
                communities = {row.get("community") for row in verified_group}
                self.active_entities["community"] = next(iter(communities)) if len(communities) == 1 else None
                self.set_dialogue_state({"action": "general"})
                self.last_sale_projects = []
                self.transaction_names = None
                self.transaction_offset = 0
            if compared := (verified_group or retrieval_result.get("_compared_projects")):
                turn["compared_projects"] = [{key: row[key] for key in (
                    "id", "key", "name", "price", "price_kind", "sales_count", "community", "developer", "verified_sale_key"
                ) if key in row} for row in compared if row.get("name")]

        # An implicit "chart that" must not reuse an unrelated older analysis.
        if (self.dialogue_state.get("action") == "area_comparison"
                and not (retrieval_result or {}).get("_analytical_result")):
            self.set_dialogue_state({"action": "general"})

        self.turns.append(turn)
        self.turn_total = int(getattr(self, "turn_total", 0) or 0) + 1

        # ---------------------------------------------------------
        # Keep memory bounded: turns leaving the recent window are
        # kept as one line each (chat_digest), not lost.
        # ---------------------------------------------------------
        if len(self.turns) > self.MAX_TURNS:
            from app.memory.chat_digest import fold_dropped

            fold_dropped(self, self.turns[: -self.MAX_TURNS])
            self.turns = self.turns[
                -self.MAX_TURNS :
            ]

    # =============================================================
    # CLEAR / RESET
    # =============================================================

    def clear(self) -> None:
        """
        Clear all conversational memory.
        """

        self.turns.clear()
        self.older_turns = []
        self.key_facts = {}
        self.turn_total = 0

        self.active_entities = {
            "city": None,
            "community": None,
            "sub_community": None,
            "project": None,
            "developer": None,
        }

        self.active_candidates = []
        self.project_browse = None

        self.last_user_question = None
        self.last_standalone_question = None
        self.pending_place_choice = None
        self.pending_project_choice = None
        self.pending_project_sales = None
        self.pending_project_comparison = None
        self.pending_project_information = None
        self.buyer_brief = None
        self.buyer_context = {}
        self.finance_scenario = None
        from app.memory.dialogue_state import empty_dialogue_state

        self.dialogue_state = empty_dialogue_state()
        self.sale_query = None
        self.transaction_names = None
        self.transaction_offset = 0
        self.last_sale_projects = []

    # =============================================================
    # DEBUG
    # =============================================================

    def debug_state(self) -> Dict[str, Any]:
        """
        Return a compact representation useful for debugging.
        """

        return {
            "active_entities": dict(
                self.active_entities
            ),
            "active_candidates": self._candidate_names(),
            "last_user_question": (
                self.last_user_question
            ),
            "last_standalone_question": (
                self.last_standalone_question
            ),
            "dialogue_state": self.get_dialogue_state(),
            "turn_count": len(self.turns),
        }
