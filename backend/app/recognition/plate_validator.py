from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

from app.recognition.ocr_result import OCRResult


@dataclass(frozen=True)
class PlateValidationResult:
    """
    Final validation result for one OCR plate reading.
    """

    raw_text: str
    cleaned_text: str
    corrected_text: str

    valid: bool
    confidence: float

    pattern_name: str | None
    state_code: str | None
    district_code: str | None

    rejection_reason: str | None
    corrections_applied: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class PlateValidator:
    """
    Validate and safely correct Indian vehicle-registration text.

    Supported formats include:

        TN12X3196
        KL07AB1234
        KA01M1234
        DL1CAB1234
        22BH1234AA
        123CD4567

    Responsibilities:
    - clean OCR output
    - reject obvious noise and timestamps
    - perform position-aware OCR correction
    - validate real Indian state and UT codes
    - recognize standard, BH-series and diplomatic formats

    This module does not:
    - perform OCR
    - combine multiple frame readings
    - perform vehicle-owner lookup
    """

    # ========================================================
    # Valid Indian state and UT registration prefixes
    # ========================================================

    VALID_STATE_CODES: frozenset[str] = frozenset(
        {
            "AN",
            "AP",
            "AR",
            "AS",
            "BR",
            "CG",
            "CH",
            "DD",
            "DL",
            "DN",
            "GA",
            "GJ",
            "HP",
            "HR",
            "JH",
            "JK",
            "KA",
            "KL",
            "LA",
            "LD",
            "MH",
            "ML",
            "MN",
            "MP",
            "MZ",
            "NL",
            "OD",
            "PB",
            "PY",
            "RJ",
            "SK",
            "TN",
            "TR",
            "TS",
            "UK",
            "UP",
            "WB",
        }
    )

    # Older prefixes which may still appear in archived or older
    # registration data.
    LEGACY_STATE_CODES: frozenset[str] = frozenset(
        {
            "OR",  # Odisha before OD
            "UA",  # Uttarakhand before UK
        }
    )

    # ========================================================
    # Patterns
    # ========================================================

    # Standard Indian plate:
    #
    # State: 2 letters
    # District: 1 or 2 digits
    # Series: 1 to 3 letters
    # Number: 4 digits
    #
    # Examples:
    # TN12X3196
    # KL07AB1234
    # DL1CAB1234
    STANDARD_PATTERN = re.compile(
        r"^(?P<state>[A-Z]{2})"
        r"(?P<district>[0-9]{1,2})"
        r"(?P<series>[A-Z]{1,3})"
        r"(?P<number>[0-9]{4})$"
    )

    # Bharat Series:
    #
    # YY BH NNNN XX
    #
    # Example:
    # 22BH1234AA
    BH_SERIES_PATTERN = re.compile(
        r"^(?P<year>[0-9]{2})"
        r"BH"
        r"(?P<number>[0-9]{4})"
        r"(?P<series>[A-Z]{1,2})$"
    )

    # Common diplomatic format:
    #
    # 123CD4567
    DIPLOMATIC_PATTERN = re.compile(
        r"^(?P<mission>[0-9]{1,3})"
        r"CD"
        r"(?P<number>[0-9]{1,4})$"
    )

    # ========================================================
    # OCR confusion maps
    # ========================================================

    # Convert OCR digits into likely letters when the expected
    # position must contain a letter.
    DIGIT_TO_LETTER: dict[str, str] = {
        "0": "O",
        "1": "I",
        "2": "Z",
        "5": "S",
        "6": "G",
        "8": "B",
    }

    # Convert OCR letters into likely digits when the expected
    # position must contain a number.
    LETTER_TO_DIGIT: dict[str, str] = {
        "O": "0",
        "Q": "0",
        "D": "0",
        "I": "1",
        "L": "1",
        "T": "1",
        "Z": "2",
        "S": "5",
        "G": "6",
        "B": "8",
    }

    def __init__(
        self,
        *,
        minimum_length: int = 8,
        maximum_length: int = 11,
        minimum_ocr_confidence: float = 0.20,

        allow_legacy_state_codes: bool = True,

        reject_numeric_only: bool = True,
        reject_alpha_only: bool = True,

        enable_position_correction: bool = True,

        maximum_corrections: int = 4,
    ) -> None:
        self._minimum_length = max(
            1,
            int(minimum_length),
        )

        self._maximum_length = max(
            self._minimum_length,
            int(maximum_length),
        )

        self._minimum_ocr_confidence = (
            self._validate_fraction(
                minimum_ocr_confidence,
                "minimum_ocr_confidence",
            )
        )

        self._allow_legacy_state_codes = bool(
            allow_legacy_state_codes
        )

        self._reject_numeric_only = bool(
            reject_numeric_only
        )

        self._reject_alpha_only = bool(
            reject_alpha_only
        )

        self._enable_position_correction = bool(
            enable_position_correction
        )

        self._maximum_corrections = max(
            0,
            int(maximum_corrections),
        )

    # ========================================================
    # Public validation methods
    # ========================================================

    def validate_ocr_result(
        self,
        result: OCRResult,
    ) -> PlateValidationResult:
        """
        Validate an OCRResult returned by OCREngine.
        """

        return self.validate_text(
            result.text,
            ocr_confidence=result.confidence,
        )

    def validate_text(
        self,
        text: str,
        *,
        ocr_confidence: float = 0.0,
    ) -> PlateValidationResult:
        """
        Clean, correct and validate one OCR text string.
        """

        raw_text = str(
            text or ""
        )

        cleaned_text = self.clean_text(
            raw_text
        )

        confidence = max(
            0.0,
            min(
                float(ocr_confidence),
                1.0,
            ),
        )

        if not cleaned_text:
            return self._reject(
                raw_text=raw_text,
                cleaned_text="",
                corrected_text="",
                confidence=confidence,
                reason="No alphanumeric text",
            )

        if (
            confidence
            < self._minimum_ocr_confidence
        ):
            return self._reject(
                raw_text=raw_text,
                cleaned_text=cleaned_text,
                corrected_text=cleaned_text,
                confidence=confidence,
                reason=(
                    "OCR confidence below threshold"
                ),
            )

        if not (
            self._minimum_length
            <= len(cleaned_text)
            <= self._maximum_length
        ):
            return self._reject(
                raw_text=raw_text,
                cleaned_text=cleaned_text,
                corrected_text=cleaned_text,
                confidence=confidence,
                reason="Invalid plate length",
            )

        if (
            self._reject_numeric_only
            and cleaned_text.isdigit()
        ):
            return self._reject(
                raw_text=raw_text,
                cleaned_text=cleaned_text,
                corrected_text=cleaned_text,
                confidence=confidence,
                reason="Numeric-only text",
            )

        if (
            self._reject_alpha_only
            and cleaned_text.isalpha()
        ):
            return self._reject(
                raw_text=raw_text,
                cleaned_text=cleaned_text,
                corrected_text=cleaned_text,
                confidence=confidence,
                reason="Alphabetic-only text",
            )

        if self._looks_like_timestamp(
            cleaned_text
        ):
            return self._reject(
                raw_text=raw_text,
                cleaned_text=cleaned_text,
                corrected_text=cleaned_text,
                confidence=confidence,
                reason="Timestamp-like text",
            )

        # Always try the unmodified OCR text first.
        direct_match = self._match_valid_pattern(
            cleaned_text
        )

        if direct_match is not None:
            return self._accept(
                raw_text=raw_text,
                cleaned_text=cleaned_text,
                corrected_text=cleaned_text,
                confidence=confidence,
                match=direct_match,
                corrections=(),
            )

        if not self._enable_position_correction:
            return self._reject(
                raw_text=raw_text,
                cleaned_text=cleaned_text,
                corrected_text=cleaned_text,
                confidence=confidence,
                reason=(
                    "No supported registration pattern matched"
                ),
            )

        corrected_candidates = (
            self._generate_corrected_candidates(
                cleaned_text
            )
        )

        for (
            corrected_text,
            corrections,
        ) in corrected_candidates:
            if (
                len(corrections)
                > self._maximum_corrections
            ):
                continue

            match = self._match_valid_pattern(
                corrected_text
            )

            if match is None:
                continue

            return self._accept(
                raw_text=raw_text,
                cleaned_text=cleaned_text,
                corrected_text=corrected_text,
                confidence=confidence,
                match=match,
                corrections=tuple(corrections),
            )

        best_corrected_text = (
            corrected_candidates[0][0]
            if corrected_candidates
            else cleaned_text
        )

        best_corrections = (
            tuple(
                corrected_candidates[0][1]
            )
            if corrected_candidates
            else ()
        )

        if (
            len(best_corrected_text) >= 2
            and best_corrected_text[:2].isalpha()
            and not self._is_valid_state_code(
                best_corrected_text[:2]
            )
        ):
            rejection_reason = (
                "Invalid Indian state or UT code"
            )
        else:
            rejection_reason = (
                "No supported registration pattern matched"
            )

        return self._reject(
            raw_text=raw_text,
            cleaned_text=cleaned_text,
            corrected_text=best_corrected_text,
            confidence=confidence,
            reason=rejection_reason,
            corrections=best_corrections,
        )

    # ========================================================
    # Cleaning
    # ========================================================

    @staticmethod
    def clean_text(
        text: str,
    ) -> str:
        """
        Remove spaces, hyphens and punctuation.

        Example:

            TN 12 X 3196
            TN-12-X-3196

        both become:

            TN12X3196
        """

        return re.sub(
            r"[^A-Z0-9]",
            "",
            str(text).upper(),
        )

    # ========================================================
    # Candidate generation
    # ========================================================

    def _generate_corrected_candidates(
        self,
        text: str,
    ) -> list[
        tuple[str, list[str]]
    ]:
        """
        Generate correction candidates in safest-first order.
        """

        candidates: list[
            tuple[str, list[str]]
        ] = []

        seen: set[str] = set()

        def add_candidate(
            candidate: str,
            corrections: list[str],
        ) -> None:
            if not candidate:
                return

            if candidate in seen:
                return

            seen.add(candidate)

            candidates.append(
                (
                    candidate,
                    corrections,
                )
            )

        # BH Series candidate.
        bh_candidate = self._correct_bh_candidate(
            text
        )

        if bh_candidate is not None:
            add_candidate(
                *bh_candidate
            )

        # Standard plates usually use a two-digit district code.
        #
        # This order fixes the earlier problem where:
        #
        # TN38CD5678
        #
        # was incorrectly shifted into:
        #
        # TN3BCD5678
        for district_length in (
            2,
            1,
        ):
            standard_candidate = (
                self._correct_standard_candidate(
                    text,
                    district_length=(
                        district_length
                    ),
                )
            )

            if standard_candidate is not None:
                add_candidate(
                    *standard_candidate
                )

        diplomatic_candidate = (
            self._correct_diplomatic_candidate(
                text
            )
        )

        if diplomatic_candidate is not None:
            add_candidate(
                *diplomatic_candidate
            )

        return candidates

    def _correct_standard_candidate(
        self,
        text: str,
        *,
        district_length: int,
    ) -> tuple[
        str,
        list[str],
    ] | None:
        """
        Correct a standard Indian registration using position rules.

        Structure:

            state letters
            district digits
            series letters
            final four digits
        """

        minimum_required_length = (
            2
            + district_length
            + 1
            + 4
        )

        if len(text) < minimum_required_length:
            return None

        chars = list(text)
        corrections: list[str] = []

        # State code positions.
        for index in range(0, 2):
            chars[index] = (
                self._force_letter(
                    chars[index],
                    index=index,
                    corrections=corrections,
                )
            )

        district_start = 2
        district_end = (
            district_start
            + district_length
        )

        # District positions.
        for index in range(
            district_start,
            district_end,
        ):
            if index >= len(chars):
                return None

            chars[index] = (
                self._force_digit(
                    chars[index],
                    index=index,
                    corrections=corrections,
                )
            )

        final_number_start = (
            len(chars) - 4
        )

        if (
            final_number_start
            <= district_end
        ):
            return None

        # Series positions.
        for index in range(
            district_end,
            final_number_start,
        ):
            chars[index] = (
                self._force_letter(
                    chars[index],
                    index=index,
                    corrections=corrections,
                )
            )

        # Final number positions.
        for index in range(
            final_number_start,
            len(chars),
        ):
            chars[index] = (
                self._force_digit(
                    chars[index],
                    index=index,
                    corrections=corrections,
                )
            )

        return (
            "".join(chars),
            corrections,
        )

    def _correct_bh_candidate(
        self,
        text: str,
    ) -> tuple[
        str,
        list[str],
    ] | None:
        """
        Correct a Bharat Series candidate.

        Structure:

            two digits
            BH
            four digits
            one or two letters
        """

        if not 9 <= len(text) <= 10:
            return None

        chars = list(text)
        corrections: list[str] = []

        chars[0] = self._force_digit(
            chars[0],
            index=0,
            corrections=corrections,
        )

        chars[1] = self._force_digit(
            chars[1],
            index=1,
            corrections=corrections,
        )

        chars[2] = self._force_letter(
            chars[2],
            index=2,
            corrections=corrections,
        )

        chars[3] = self._force_letter(
            chars[3],
            index=3,
            corrections=corrections,
        )

        # BH is fixed and must not be inferred from unrelated text.
        if chars[2] != "B":
            return None

        if chars[3] != "H":
            return None

        for index in range(4, 8):
            chars[index] = (
                self._force_digit(
                    chars[index],
                    index=index,
                    corrections=corrections,
                )
            )

        for index in range(
            8,
            len(chars),
        ):
            chars[index] = (
                self._force_letter(
                    chars[index],
                    index=index,
                    corrections=corrections,
                )
            )

        return (
            "".join(chars),
            corrections,
        )

    def _correct_diplomatic_candidate(
        self,
        text: str,
    ) -> tuple[
        str,
        list[str],
    ] | None:
        """
        Correct a diplomatic candidate containing CD.
        """

        if not 5 <= len(text) <= 9:
            return None

        for mission_length in (
            3,
            2,
            1,
        ):
            if (
                len(text)
                < mission_length + 3
            ):
                continue

            chars = list(text)
            corrections: list[str] = []

            for index in range(
                0,
                mission_length,
            ):
                chars[index] = (
                    self._force_digit(
                        chars[index],
                        index=index,
                        corrections=corrections,
                    )
                )

            cd_start = mission_length
            cd_end = cd_start + 2

            chars[cd_start] = (
                self._force_letter(
                    chars[cd_start],
                    index=cd_start,
                    corrections=corrections,
                )
            )

            chars[cd_start + 1] = (
                self._force_letter(
                    chars[cd_start + 1],
                    index=cd_start + 1,
                    corrections=corrections,
                )
            )

            if (
                chars[cd_start] != "C"
                or chars[cd_start + 1] != "D"
            ):
                continue

            for index in range(
                cd_end,
                len(chars),
            ):
                chars[index] = (
                    self._force_digit(
                        chars[index],
                        index=index,
                        corrections=corrections,
                    )
                )

            return (
                "".join(chars),
                corrections,
            )

        return None

    # ========================================================
    # Character correction
    # ========================================================

    def _force_letter(
        self,
        character: str,
        *,
        index: int,
        corrections: list[str],
    ) -> str:
        if character.isalpha():
            return character

        replacement = self.DIGIT_TO_LETTER.get(
            character
        )

        if replacement is None:
            return character

        corrections.append(
            f"{index}:{character}->{replacement}"
        )

        return replacement

    def _force_digit(
        self,
        character: str,
        *,
        index: int,
        corrections: list[str],
    ) -> str:
        if character.isdigit():
            return character

        replacement = self.LETTER_TO_DIGIT.get(
            character
        )

        if replacement is None:
            return character

        corrections.append(
            f"{index}:{character}->{replacement}"
        )

        return replacement

    # ========================================================
    # Pattern matching
    # ========================================================

    def _match_valid_pattern(
        self,
        text: str,
    ) -> dict[str, str | None] | None:
        standard_match = (
            self.STANDARD_PATTERN.fullmatch(
                text
            )
        )

        if standard_match is not None:
            state_code = standard_match.group(
                "state"
            )

            if not self._is_valid_state_code(
                state_code
            ):
                return None

            return {
                "pattern_name": (
                    "india_standard"
                ),
                "state_code": state_code,
                "district_code": (
                    standard_match.group(
                        "district"
                    )
                ),
            }

        bh_match = (
            self.BH_SERIES_PATTERN.fullmatch(
                text
            )
        )

        if bh_match is not None:
            return {
                "pattern_name": (
                    "india_bh_series"
                ),
                "state_code": None,
                "district_code": None,
            }

        diplomatic_match = (
            self.DIPLOMATIC_PATTERN.fullmatch(
                text
            )
        )

        if diplomatic_match is not None:
            return {
                "pattern_name": (
                    "india_diplomatic"
                ),
                "state_code": None,
                "district_code": None,
            }

        return None

    def _is_valid_state_code(
        self,
        state_code: str,
    ) -> bool:
        if (
            state_code
            in self.VALID_STATE_CODES
        ):
            return True

        if (
            self._allow_legacy_state_codes
            and state_code
            in self.LEGACY_STATE_CODES
        ):
            return True

        return False

    # ========================================================
    # Noise rejection
    # ========================================================

    @staticmethod
    def _looks_like_timestamp(
        text: str,
    ) -> bool:
        """
        Reject common timestamp-like OCR outputs.

        Examples from CCTV overlays often resemble:

            13072026
            17012026
            122022026
        """

        if text.isdigit():
            return len(text) >= 6

        digit_count = sum(
            character.isdigit()
            for character in text
        )

        letter_count = sum(
            character.isalpha()
            for character in text
        )

        if (
            len(text) >= 8
            and digit_count >= 7
            and letter_count <= 1
        ):
            return True

        return False

    # ========================================================
    # Result builders
    # ========================================================

    @staticmethod
    def _accept(
        *,
        raw_text: str,
        cleaned_text: str,
        corrected_text: str,
        confidence: float,
        match: dict[str, str | None],
        corrections: tuple[str, ...],
    ) -> PlateValidationResult:
        return PlateValidationResult(
            raw_text=raw_text,
            cleaned_text=cleaned_text,
            corrected_text=corrected_text,
            valid=True,
            confidence=round(
                float(confidence),
                4,
            ),
            pattern_name=str(
                match["pattern_name"]
            ),
            state_code=(
                str(match["state_code"])
                if match["state_code"]
                is not None
                else None
            ),
            district_code=(
                str(match["district_code"])
                if match["district_code"]
                is not None
                else None
            ),
            rejection_reason=None,
            corrections_applied=corrections,
        )

    @staticmethod
    def _reject(
        *,
        raw_text: str,
        cleaned_text: str,
        corrected_text: str,
        confidence: float,
        reason: str,
        corrections: tuple[str, ...] = (),
    ) -> PlateValidationResult:
        return PlateValidationResult(
            raw_text=raw_text,
            cleaned_text=cleaned_text,
            corrected_text=corrected_text,
            valid=False,
            confidence=round(
                float(confidence),
                4,
            ),
            pattern_name=None,
            state_code=None,
            district_code=None,
            rejection_reason=reason,
            corrections_applied=corrections,
        )

    # ========================================================
    # Status
    # ========================================================

    def status(self) -> dict[str, Any]:
        state_codes = set(
            self.VALID_STATE_CODES
        )

        if self._allow_legacy_state_codes:
            state_codes.update(
                self.LEGACY_STATE_CODES
            )

        return {
            "minimum_length": (
                self._minimum_length
            ),
            "maximum_length": (
                self._maximum_length
            ),
            "minimum_ocr_confidence": (
                self._minimum_ocr_confidence
            ),
            "allow_legacy_state_codes": (
                self._allow_legacy_state_codes
            ),
            "reject_numeric_only": (
                self._reject_numeric_only
            ),
            "reject_alpha_only": (
                self._reject_alpha_only
            ),
            "enable_position_correction": (
                self._enable_position_correction
            ),
            "maximum_corrections": (
                self._maximum_corrections
            ),
            "supported_state_codes": sorted(
                state_codes
            ),
            "supported_patterns": [
                "india_standard",
                "india_bh_series",
                "india_diplomatic",
            ],
        }

    # ========================================================
    # Utility
    # ========================================================

    @staticmethod
    def _validate_fraction(
        value: float,
        field_name: str,
    ) -> float:
        converted = float(value)

        if not 0.0 <= converted <= 1.0:
            raise ValueError(
                f"{field_name} must be "
                "between 0 and 1."
            )

        return converted


plate_validator = PlateValidator()