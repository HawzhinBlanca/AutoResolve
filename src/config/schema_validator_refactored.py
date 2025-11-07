"""
Configuration Schema Validation - REFACTORED

New approach using:
- Type-safe schema definitions (dataclasses instead of dicts)
- Visitor pattern for validation logic
- Fluent API for schema building
- Immutable constraint objects
"""

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Type, Union

logger = logging.getLogger(__name__)


# ============================================================================
# CONSTRAINTS (Value Objects)
# ============================================================================


class ConstraintType(Enum):
    """Types of constraints."""

    TYPE = "type"
    RANGE = "range"
    CHOICES = "choices"


@dataclass(frozen=True)
class Constraint:
    """Immutable constraint definition."""

    constraint_type: ConstraintType
    value: Any

    def validate(self, data: Any) -> bool:
        """Check if data satisfies this constraint."""
        if self.constraint_type == ConstraintType.TYPE:
            return isinstance(data, self.value)

        elif self.constraint_type == ConstraintType.RANGE:
            min_val, max_val = self.value
            return min_val <= data <= max_val

        elif self.constraint_type == ConstraintType.CHOICES:
            return data in self.value

        return True

    def error_message(self) -> str:
        """Human-readable error message."""
        if self.constraint_type == ConstraintType.TYPE:
            return f"Must be type {self.value.__name__}"

        elif self.constraint_type == ConstraintType.RANGE:
            min_val, max_val = self.value
            return f"Must be between {min_val} and {max_val}"

        elif self.constraint_type == ConstraintType.CHOICES:
            choices = ", ".join(str(c) for c in self.value)
            return f"Must be one of: {choices}"

        return "Invalid constraint"


# ============================================================================
# FIELD SCHEMA (Type-Safe Alternative to Dicts)
# ============================================================================


@dataclass
class FieldSchema:
    """Schema definition for a single configuration field."""

    name: str
    expected_type: Type
    constraints: List[Constraint]
    required: bool = True
    default: Optional[Any] = None

    def __post_init__(self):
        """Validate field configuration."""
        if self.default is not None and not isinstance(self.default, self.expected_type):
            raise TypeError(
                f"Default value {self.default} doesn't match type {self.expected_type.__name__}"
            )

    def validate(self, value: Any) -> tuple[bool, Optional[str]]:
        """
        Validate value against this field schema.

        Returns:
            (is_valid, error_message)
        """
        # Type check first
        if not isinstance(value, self.expected_type):
            return (
                False,
                f"{self.name}: Expected {self.expected_type.__name__}, got {type(value).__name__}",
            )

        # Check all constraints
        for constraint in self.constraints:
            if not constraint.validate(value):
                return False, f"{self.name}: {constraint.error_message()}"

        return True, None

    def get_default_or_raise(self) -> Any:
        """Get default value or raise if required."""
        if self.default is not None:
            return self.default

        if self.required:
            raise ValueError(f"Required field missing: {self.name}")

        return None


# ============================================================================
# BUILDERS (Fluent API for Schema Creation)
# ============================================================================


class FieldBuilder:
    """Fluent builder for creating field schemas."""

    def __init__(self, name: str, field_type: Type):
        self.name = name
        self.field_type = field_type
        self.constraints: List[Constraint] = []
        self._required = True
        self._default = None

    def min_value(self, value: Union[int, float]) -> "FieldBuilder":
        """Add minimum value constraint."""
        # Remove existing range constraint if present
        self.constraints = [
            c for c in self.constraints if c.constraint_type != ConstraintType.RANGE
        ]

        max_val = float("inf")
        if self.constraints:
            existing = [c for c in self.constraints if c.constraint_type == ConstraintType.RANGE]
            if existing:
                max_val = existing[0].value[1]

        self.constraints.append(Constraint(ConstraintType.RANGE, (value, max_val)))
        return self

    def max_value(self, value: Union[int, float]) -> "FieldBuilder":
        """Add maximum value constraint."""
        self.constraints = [
            c for c in self.constraints if c.constraint_type != ConstraintType.RANGE
        ]

        min_val = float("-inf")
        existing = [c for c in self.constraints if c.constraint_type == ConstraintType.RANGE]
        if existing:
            min_val = existing[0].value[0]

        self.constraints.append(Constraint(ConstraintType.RANGE, (min_val, value)))
        return self

    def between(self, min_val: Union[int, float], max_val: Union[int, float]) -> "FieldBuilder":
        """Add range constraint."""
        self.constraints = [
            c for c in self.constraints if c.constraint_type != ConstraintType.RANGE
        ]
        self.constraints.append(Constraint(ConstraintType.RANGE, (min_val, max_val)))
        return self

    def choices(self, *options: Any) -> "FieldBuilder":
        """Add choices constraint."""
        self.constraints = [
            c for c in self.constraints if c.constraint_type != ConstraintType.CHOICES
        ]
        self.constraints.append(Constraint(ConstraintType.CHOICES, list(options)))
        return self

    def default(self, value: Any) -> "FieldBuilder":
        """Set default value."""
        self._default = value
        return self

    def optional(self) -> "FieldBuilder":
        """Mark as optional."""
        self._required = False
        return self

    def required(self) -> "FieldBuilder":
        """Mark as required."""
        self._required = True
        return self

    def build(self) -> FieldSchema:
        """Build the field schema."""
        return FieldSchema(
            name=self.name,
            expected_type=self.field_type,
            constraints=self.constraints,
            required=self._required,
            default=self._default,
        )


class SectionBuilder:
    """Builder for configuration sections."""

    def __init__(self, section_name: str):
        self.section_name = section_name
        self.fields: List[FieldSchema] = []

    def field(self, name: str, field_type: Type) -> FieldBuilder:
        """Start building a new field."""
        return FieldBuilder(name, field_type)

    def add_field(self, field: FieldSchema) -> "SectionBuilder":
        """Add built field to section."""
        self.fields.append(field)
        return self

    def build(self) -> "Section":
        """Build the section."""
        return Section(self.section_name, self.fields)


# ============================================================================
# SECTION & SCHEMA
# ============================================================================


@dataclass
class Section:
    """Configuration section with typed fields."""

    name: str
    fields: List[FieldSchema]

    def get_field(self, field_name: str) -> Optional[FieldSchema]:
        """Get field by name."""
        for field in self.fields:
            if field.name == field_name:
                return field
        return None

    def validate_section(self, data: Dict[str, Any]) -> tuple[bool, List[str]]:
        """
        Validate entire section.

        Returns:
            (is_valid, error_messages)
        """
        errors = []

        for field in self.fields:
            if field.name not in data:
                if field.required:
                    errors.append(f"Missing required field: {field.name}")
                continue

            value = data[field.name]
            is_valid, error_msg = field.validate(value)

            if not is_valid:
                errors.append(error_msg)

        return len(errors) == 0, errors


class ConfigSchema:
    """Complete configuration schema."""

    def __init__(self, sections: List[Section]):
        self.sections = sections
        self._section_map = {s.name: s for s in sections}

    def get_section(self, section_name: str) -> Optional[Section]:
        """Get section by name."""
        return self._section_map.get(section_name)

    def validate(self, config_dict: Dict[str, Dict[str, Any]]) -> tuple[bool, Dict[str, List[str]]]:
        """
        Validate entire configuration.

        Returns:
            (is_valid, errors_by_section)
        """
        all_errors = {}

        for section in self.sections:
            section_data = config_dict.get(section.name, {})
            is_valid, errors = section.validate_section(section_data)

            if not is_valid:
                all_errors[section.name] = errors

        return len(all_errors) == 0, all_errors


# ============================================================================
# SCHEMA FACTORY (Pre-built schemas)
# ============================================================================


class SchemaFactory:
    """Factory for creating pre-defined configuration schemas."""

    @staticmethod
    def create_embeddings_section() -> Section:
        """Create embeddings configuration section."""
        builder = SectionBuilder("embeddings")

        builder.add_field(
            FieldBuilder("default_model", str).choices("clip", "vjepa").default("vjepa").build()
        )

        builder.add_field(
            FieldBuilder("backend", str).choices("mps", "cuda", "cpu").default("cpu").build()
        )

        builder.add_field(FieldBuilder("fps", float).between(0.1, 30.0).default(1.0).build())

        builder.add_field(FieldBuilder("window", int).between(1, 64).default(16).build())

        builder.add_field(
            FieldBuilder("crop", int).choices(112, 224, 256, 384, 512).default(256).build()
        )

        builder.add_field(
            FieldBuilder("max_rss_gb", float).between(4.0, 128.0).default(16.0).build()
        )

        builder.add_field(FieldBuilder("max_segments", int).between(1, 10000).default(500).build())

        builder.add_field(FieldBuilder("seed", int).min_value(0).default(1234).build())

        builder.add_field(
            FieldBuilder("strategy", str)
            .choices("cls", "patch_mean", "temp_attn")
            .default("temp_attn")
            .build()
        )

        return builder.build()

    @staticmethod
    def create_silence_section() -> Section:
        """Create silence detection configuration section."""
        builder = SectionBuilder("ops.silence")

        builder.add_field(
            FieldBuilder("rms_thresh_db", float).between(-60.0, 0.0).default(-34.0).build()
        )

        builder.add_field(
            FieldBuilder("min_silence_s", float).between(0.1, 5.0).default(0.35).build()
        )

        builder.add_field(
            FieldBuilder("min_keep_s", float).between(0.1, 10.0).default(0.40).build()
        )

        builder.add_field(FieldBuilder("pad_s", float).between(0.0, 1.0).default(0.05).build())

        return builder.build()

    @staticmethod
    def create_full_schema() -> ConfigSchema:
        """Create complete configuration schema."""
        return ConfigSchema(
            [
                SchemaFactory.create_embeddings_section(),
                SchemaFactory.create_silence_section(),
                # More sections can be added here
            ]
        )


# ============================================================================
# VALIDATOR (Main API)
# ============================================================================


class SchemaValidator:
    """Validates configuration against schema."""

    def __init__(self, schema: ConfigSchema):
        self.schema = schema

    def validate(self, config: Dict[str, Dict[str, Any]]) -> tuple[bool, Dict[str, List[str]]]:
        """
        Validate configuration against schema.

        Returns:
            (is_valid, errors_by_section)
        """
        is_valid, errors = self.schema.validate(config)

        if not is_valid:
            logger.error(f"Configuration validation failed: {errors}")
        else:
            logger.info("Configuration validation successful")

        return is_valid, errors


# ============================================================================
# PUBLIC API (Simple to use)
# ============================================================================


def create_validator() -> SchemaValidator:
    """Create a validator with default schema."""
    schema = SchemaFactory.create_full_schema()
    return SchemaValidator(schema)


def validate_config(config: Dict[str, Dict[str, Any]]) -> bool:
    """
    Quick validation function.

    Returns True if valid, False otherwise.
    """
    validator = create_validator()
    is_valid, _ = validator.validate(config)
    return is_valid
