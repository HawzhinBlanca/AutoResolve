"""
Comprehensive tests for refactored schema_validator_refactored.py module.

Tests cover:
- Constraint validation system
- FieldSchema type safety
- FieldBuilder fluent API
- SectionBuilder fluent API
- ConfigSchema and validation
- SchemaFactory pre-built schemas
- End-to-end validation scenarios
"""

from typing import Type

import pytest

from src.config.schema_validator_refactored import (  # Enums and constraints; Field schema; Builders; Schema components; Factory; Main validator; Public API
    ConfigSchema,
    Constraint,
    ConstraintType,
    FieldBuilder,
    FieldSchema,
    SchemaFactory,
    SchemaValidator,
    Section,
    SectionBuilder,
    create_validator,
    validate_config,
)

# ============================================================================
# CONSTRAINT TESTS
# ============================================================================


class TestConstraintType:
    """Test ConstraintType enum."""

    def test_constraint_types_defined(self):
        """Test that constraint types are defined."""
        assert ConstraintType.TYPE
        assert ConstraintType.RANGE
        assert ConstraintType.CHOICES


class TestConstraint:
    """Test Constraint value object."""

    def test_create_type_constraint(self):
        """Test creating type constraint."""
        constraint = Constraint(ConstraintType.TYPE, float)
        assert constraint.constraint_type == ConstraintType.TYPE
        assert constraint.value == float

    def test_create_range_constraint(self):
        """Test creating range constraint."""
        constraint = Constraint(ConstraintType.RANGE, (0.1, 30.0))
        assert constraint.constraint_type == ConstraintType.RANGE
        assert constraint.value == (0.1, 30.0)

    def test_create_choices_constraint(self):
        """Test creating choices constraint."""
        constraint = Constraint(ConstraintType.CHOICES, ["a", "b", "c"])
        assert constraint.constraint_type == ConstraintType.CHOICES
        assert constraint.value == ["a", "b", "c"]

    def test_constraint_is_frozen(self):
        """Test that constraints are immutable."""
        constraint = Constraint(ConstraintType.TYPE, float)
        with pytest.raises(AttributeError):
            constraint.value = int

    def test_validate_type_constraint_passes(self):
        """Test type constraint validation passes."""
        constraint = Constraint(ConstraintType.TYPE, float)
        assert constraint.validate(3.14) is True

    def test_validate_type_constraint_fails(self):
        """Test type constraint validation fails."""
        constraint = Constraint(ConstraintType.TYPE, float)
        assert constraint.validate(3) is False

    def test_validate_range_constraint_passes(self):
        """Test range constraint validation passes."""
        constraint = Constraint(ConstraintType.RANGE, (0.1, 30.0))
        assert constraint.validate(15.0) is True

    def test_validate_range_constraint_fails_below(self):
        """Test range constraint validation fails below."""
        constraint = Constraint(ConstraintType.RANGE, (0.1, 30.0))
        assert constraint.validate(0.05) is False

    def test_validate_range_constraint_fails_above(self):
        """Test range constraint validation fails above."""
        constraint = Constraint(ConstraintType.RANGE, (0.1, 30.0))
        assert constraint.validate(31.0) is False

    def test_validate_range_constraint_boundary_min(self):
        """Test range constraint at boundary (min)."""
        constraint = Constraint(ConstraintType.RANGE, (0.1, 30.0))
        assert constraint.validate(0.1) is True

    def test_validate_range_constraint_boundary_max(self):
        """Test range constraint at boundary (max)."""
        constraint = Constraint(ConstraintType.RANGE, (0.1, 30.0))
        assert constraint.validate(30.0) is True

    def test_validate_choices_constraint_passes(self):
        """Test choices constraint validation passes."""
        constraint = Constraint(ConstraintType.CHOICES, ["clip", "vjepa"])
        assert constraint.validate("clip") is True

    def test_validate_choices_constraint_fails(self):
        """Test choices constraint validation fails."""
        constraint = Constraint(ConstraintType.CHOICES, ["clip", "vjepa"])
        assert constraint.validate("invalid") is False

    def test_error_message_type(self):
        """Test error message for type constraint."""
        constraint = Constraint(ConstraintType.TYPE, float)
        msg = constraint.error_message()
        assert "float" in msg
        assert "type" in msg.lower()

    def test_error_message_range(self):
        """Test error message for range constraint."""
        constraint = Constraint(ConstraintType.RANGE, (0.1, 30.0))
        msg = constraint.error_message()
        assert "0.1" in msg
        assert "30.0" in msg

    def test_error_message_choices(self):
        """Test error message for choices constraint."""
        constraint = Constraint(ConstraintType.CHOICES, ["a", "b"])
        msg = constraint.error_message()
        assert "a" in msg
        assert "b" in msg


# ============================================================================
# FIELD SCHEMA TESTS
# ============================================================================


class TestFieldSchema:
    """Test FieldSchema type-safe field definition."""

    def test_create_field_schema(self):
        """Test creating field schema."""
        field = FieldSchema(
            name="fps", expected_type=float, constraints=[], required=True, default=1.0
        )
        assert field.name == "fps"
        assert field.expected_type == float
        assert field.required is True
        assert field.default == 1.0

    def test_field_schema_with_constraints(self):
        """Test field schema with constraints."""
        constraints = [
            Constraint(ConstraintType.RANGE, (0.1, 30.0)),
        ]
        field = FieldSchema(
            name="fps", expected_type=float, constraints=constraints, required=True, default=1.0
        )
        assert len(field.constraints) == 1

    def test_field_schema_default_value_type_check(self):
        """Test that default value must match field type."""
        with pytest.raises(TypeError):
            FieldSchema(name="fps", expected_type=float, constraints=[], default="not_a_float")

    def test_validate_field_passes(self):
        """Test field validation passes."""
        field = FieldSchema(
            name="fps",
            expected_type=float,
            constraints=[Constraint(ConstraintType.RANGE, (0.1, 30.0))],
            required=True,
        )
        is_valid, error = field.validate(1.5)
        assert is_valid is True
        assert error is None

    def test_validate_field_type_mismatch(self):
        """Test field validation fails on type mismatch."""
        field = FieldSchema(name="fps", expected_type=float, constraints=[], required=True)
        is_valid, error = field.validate("not_float")
        assert is_valid is False
        assert "Expected float" in error

    def test_validate_field_constraint_violation(self):
        """Test field validation fails on constraint violation."""
        field = FieldSchema(
            name="fps",
            expected_type=float,
            constraints=[Constraint(ConstraintType.RANGE, (0.1, 30.0))],
            required=True,
        )
        is_valid, error = field.validate(50.0)
        assert is_valid is False
        assert "between" in error.lower()

    def test_get_default_or_raise_returns_default(self):
        """Test getting default value."""
        field = FieldSchema(name="fps", expected_type=float, constraints=[], default=1.0)
        assert field.get_default_or_raise() == 1.0

    def test_get_default_or_raise_fails_when_required(self):
        """Test getting default fails for required field without default."""
        field = FieldSchema(
            name="fps", expected_type=float, constraints=[], required=True, default=None
        )
        with pytest.raises(ValueError, match="Required field"):
            field.get_default_or_raise()

    def test_optional_field_without_default(self):
        """Test optional field without default."""
        field = FieldSchema(
            name="optional_field", expected_type=str, constraints=[], required=False, default=None
        )
        assert field.get_default_or_raise() is None


# ============================================================================
# FIELD BUILDER TESTS
# ============================================================================


class TestFieldBuilder:
    """Test FieldBuilder fluent API."""

    def test_build_simple_field(self):
        """Test building simple field."""
        field = FieldBuilder("fps", float).build()
        assert field.name == "fps"
        assert field.expected_type == float
        assert field.required is True

    def test_builder_with_range(self):
        """Test builder with range constraint."""
        field = FieldBuilder("fps", float).between(0.1, 30.0).build()
        assert len(field.constraints) == 1
        assert field.constraints[0].constraint_type == ConstraintType.RANGE

    def test_builder_with_min_max(self):
        """Test builder with separate min/max."""
        field = FieldBuilder("fps", float).min_value(0.1).max_value(30.0).build()
        assert len(field.constraints) == 1

    def test_builder_with_choices(self):
        """Test builder with choices constraint."""
        field = FieldBuilder("backend", str).choices("mps", "cuda", "cpu").build()
        assert len(field.constraints) == 1
        assert field.constraints[0].constraint_type == ConstraintType.CHOICES

    def test_builder_with_default(self):
        """Test builder with default value."""
        field = FieldBuilder("fps", float).default(1.0).build()
        assert field.default == 1.0

    def test_builder_optional(self):
        """Test builder with optional flag."""
        field = FieldBuilder("optional_field", str).optional().build()
        assert field.required is False

    def test_builder_required(self):
        """Test builder with required flag."""
        field = FieldBuilder("required_field", str).required().build()
        assert field.required is True

    def test_builder_fluent_chaining(self):
        """Test fluent chaining of builder methods."""
        field = FieldBuilder("fps", float).between(0.1, 30.0).default(1.0).required().build()
        assert field.name == "fps"
        assert field.expected_type == float
        assert field.default == 1.0
        assert field.required is True

    def test_builder_multiple_constraints_replaced(self):
        """Test that multiple range constraints replace each other."""
        field = (
            FieldBuilder("value", float)
            .between(0.0, 10.0)
            .between(1.0, 5.0)  # Should replace previous
            .build()
        )
        # Should only have one constraint
        range_constraints = [
            c for c in field.constraints if c.constraint_type == ConstraintType.RANGE
        ]
        assert len(range_constraints) == 1


# ============================================================================
# SECTION BUILDER TESTS
# ============================================================================


class TestSectionBuilder:
    """Test SectionBuilder fluent API."""

    def test_build_empty_section(self):
        """Test building empty section."""
        section = SectionBuilder("test_section").build()
        assert section.name == "test_section"
        assert len(section.fields) == 0

    def test_builder_add_field(self):
        """Test adding field to section."""
        field = FieldBuilder("fps", float).between(0.1, 30.0).build()
        section = SectionBuilder("embeddings").add_field(field).build()
        assert len(section.fields) == 1

    def test_builder_add_multiple_fields(self):
        """Test adding multiple fields."""
        field1 = FieldBuilder("fps", float).between(0.1, 30.0).build()
        field2 = FieldBuilder("backend", str).choices("cpu", "cuda").build()

        section = SectionBuilder("embeddings").add_field(field1).add_field(field2).build()
        assert len(section.fields) == 2

    def test_builder_fluent_chaining(self):
        """Test fluent chaining."""
        section = (
            SectionBuilder("embeddings")
            .add_field(FieldBuilder("fps", float).between(0.1, 30.0).build())
            .add_field(FieldBuilder("backend", str).choices("cpu", "cuda").build())
            .build()
        )
        assert len(section.fields) == 2


# ============================================================================
# SECTION TESTS
# ============================================================================


class TestSection:
    """Test Section configuration section."""

    def test_get_field_by_name(self):
        """Test getting field by name."""
        field = FieldBuilder("fps", float).build()
        section = Section("embeddings", [field])

        found = section.get_field("fps")
        assert found is not None
        assert found.name == "fps"

    def test_get_field_not_found(self):
        """Test getting non-existent field."""
        section = Section("embeddings", [])
        found = section.get_field("nonexistent")
        assert found is None

    def test_validate_section_all_valid(self):
        """Test section validation with all valid data."""
        field = FieldBuilder("fps", float).between(0.1, 30.0).required().build()
        section = Section("embeddings", [field])

        is_valid, errors = section.validate_section({"fps": 1.5})
        assert is_valid is True
        assert len(errors) == 0

    def test_validate_section_missing_required(self):
        """Test section validation with missing required field."""
        field = FieldBuilder("fps", float).between(0.1, 30.0).required().build()
        section = Section("embeddings", [field])

        is_valid, errors = section.validate_section({})
        assert is_valid is False
        assert any("Missing required" in e for e in errors)

    def test_validate_section_type_error(self):
        """Test section validation with type error."""
        field = FieldBuilder("fps", float).between(0.1, 30.0).required().build()
        section = Section("embeddings", [field])

        is_valid, errors = section.validate_section({"fps": "not_a_number"})
        assert is_valid is False

    def test_validate_section_constraint_error(self):
        """Test section validation with constraint error."""
        field = FieldBuilder("fps", float).between(0.1, 30.0).required().build()
        section = Section("embeddings", [field])

        is_valid, errors = section.validate_section({"fps": 50.0})
        assert is_valid is False


# ============================================================================
# CONFIG SCHEMA TESTS
# ============================================================================


class TestConfigSchema:
    """Test complete ConfigSchema."""

    def test_create_schema(self):
        """Test creating configuration schema."""
        section = Section("embeddings", [])
        schema = ConfigSchema([section])
        assert len(schema.sections) == 1

    def test_get_section_by_name(self):
        """Test getting section by name."""
        section = Section("embeddings", [])
        schema = ConfigSchema([section])

        found = schema.get_section("embeddings")
        assert found is not None
        assert found.name == "embeddings"

    def test_get_section_not_found(self):
        """Test getting non-existent section."""
        schema = ConfigSchema([])
        found = schema.get_section("nonexistent")
        assert found is None

    def test_validate_all_valid(self):
        """Test schema validation with all valid data."""
        field = FieldBuilder("fps", float).between(0.1, 30.0).required().build()
        section = Section("embeddings", [field])
        schema = ConfigSchema([section])

        config = {"embeddings": {"fps": 1.5}}
        is_valid, errors = schema.validate(config)
        assert is_valid is True

    def test_validate_with_errors(self):
        """Test schema validation with errors."""
        field = FieldBuilder("fps", float).between(0.1, 30.0).required().build()
        section = Section("embeddings", [field])
        schema = ConfigSchema([section])

        config = {"embeddings": {"fps": 50.0}}
        is_valid, errors = schema.validate(config)
        assert is_valid is False
        assert "embeddings" in errors

    def test_validate_multiple_sections(self):
        """Test validating multiple sections."""
        field1 = FieldBuilder("fps", float).between(0.1, 30.0).required().build()
        field2 = FieldBuilder("threshold", float).between(-60, 0).required().build()

        section1 = Section("embeddings", [field1])
        section2 = Section("ops.silence", [field2])
        schema = ConfigSchema([section1, section2])

        config = {"embeddings": {"fps": 1.5}, "ops.silence": {"threshold": -34.0}}
        is_valid, errors = schema.validate(config)
        assert is_valid is True


# ============================================================================
# SCHEMA FACTORY TESTS
# ============================================================================


class TestSchemaFactory:
    """Test SchemaFactory pre-built schemas."""

    def test_create_embeddings_section(self):
        """Test creating embeddings section."""
        section = SchemaFactory.create_embeddings_section()
        assert section.name == "embeddings"
        assert len(section.fields) > 0

    def test_embeddings_section_has_fps_field(self):
        """Test embeddings section has fps field."""
        section = SchemaFactory.create_embeddings_section()
        fps_field = section.get_field("fps")
        assert fps_field is not None

    def test_embeddings_section_has_backend_field(self):
        """Test embeddings section has backend field."""
        section = SchemaFactory.create_embeddings_section()
        backend_field = section.get_field("backend")
        assert backend_field is not None

    def test_embeddings_section_has_valid_constraints(self):
        """Test embeddings section fields have valid constraints."""
        section = SchemaFactory.create_embeddings_section()
        fps_field = section.get_field("fps")
        assert len(fps_field.constraints) > 0

    def test_create_silence_section(self):
        """Test creating silence section."""
        section = SchemaFactory.create_silence_section()
        assert section.name == "ops.silence"
        assert len(section.fields) > 0

    def test_silence_section_has_threshold_field(self):
        """Test silence section has rms_thresh_db field."""
        section = SchemaFactory.create_silence_section()
        field = section.get_field("rms_thresh_db")
        assert field is not None

    def test_create_full_schema(self):
        """Test creating full schema."""
        schema = SchemaFactory.create_full_schema()
        assert len(schema.sections) >= 2  # At least embeddings and silence

    def test_full_schema_has_embeddings(self):
        """Test full schema includes embeddings section."""
        schema = SchemaFactory.create_full_schema()
        embeddings = schema.get_section("embeddings")
        assert embeddings is not None

    def test_full_schema_has_silence(self):
        """Test full schema includes silence section."""
        schema = SchemaFactory.create_full_schema()
        silence = schema.get_section("ops.silence")
        assert silence is not None


# ============================================================================
# SCHEMA VALIDATOR TESTS
# ============================================================================


class TestSchemaValidator:
    """Test main SchemaValidator."""

    def test_create_validator(self):
        """Test creating validator."""
        schema = SchemaFactory.create_full_schema()
        validator = SchemaValidator(schema)
        assert validator.schema is schema

    def test_validate_valid_config(self):
        """Test validation of valid config with minimal required fields."""
        schema = SchemaFactory.create_full_schema()
        validator = SchemaValidator(schema)

        # Provide all required fields from embeddings section
        config = {
            "embeddings": {
                "default_model": "vjepa",
                "backend": "cpu",
                "fps": 1.0,
                "window": 16,
                "crop": 256,
                "max_rss_gb": 16.0,
                "max_segments": 500,
                "seed": 1234,
                "strategy": "temp_attn",
            },
            "ops.silence": {
                "rms_thresh_db": -34.0,
                "min_silence_s": 0.35,
                "min_keep_s": 0.40,
                "pad_s": 0.05,
            },
        }

        is_valid, errors = validator.validate(config)
        assert is_valid is True, f"Validation failed: {errors}"

    def test_validate_invalid_config(self):
        """Test validation of invalid config."""
        schema = SchemaFactory.create_full_schema()
        validator = SchemaValidator(schema)

        config = {
            "embeddings": {"fps": 50.0, "backend": "invalid"}  # Out of range  # Invalid choice
        }

        is_valid, errors = validator.validate(config)
        assert is_valid is False


# ============================================================================
# PUBLIC API TESTS
# ============================================================================


class TestPublicAPI:
    """Test public API functions."""

    def test_create_validator_function(self):
        """Test create_validator function."""
        validator = create_validator()
        assert isinstance(validator, SchemaValidator)

    def test_validate_config_function(self):
        """Test validate_config function."""
        config = {
            "embeddings": {
                "default_model": "vjepa",
                "backend": "cpu",
                "fps": 1.0,
                "window": 16,
                "crop": 256,
                "max_rss_gb": 16.0,
                "max_segments": 500,
                "seed": 1234,
                "strategy": "temp_attn",
            },
            "ops.silence": {
                "rms_thresh_db": -34.0,
                "min_silence_s": 0.35,
                "min_keep_s": 0.40,
                "pad_s": 0.05,
            },
        }

        result = validate_config(config)
        assert result is True

    def test_validate_config_invalid(self):
        """Test validate_config with invalid data."""
        config = {"embeddings": {"fps": "invalid"}}

        result = validate_config(config)
        assert result is False


# ============================================================================
# INTEGRATION & END-TO-END TESTS
# ============================================================================


class TestIntegration:
    """Integration tests for schema validation system."""

    def test_end_to_end_field_to_validation(self):
        """Test complete flow from field builder to validation."""
        # Build field
        field = FieldBuilder("fps", float).between(0.1, 30.0).default(1.0).required().build()

        # Build section
        section = SectionBuilder("embeddings").add_field(field).build()

        # Create schema
        schema = ConfigSchema([section])

        # Validate
        config = {"embeddings": {"fps": 1.5}}
        is_valid, errors = schema.validate(config)
        assert is_valid is True

    def test_complex_schema_validation(self):
        """Test validation of complex schema."""
        # Create multiple fields with different constraints
        field1 = FieldBuilder("fps", float).between(0.1, 30.0).default(1.0).build()

        field2 = FieldBuilder("backend", str).choices("mps", "cuda", "cpu").default("cpu").build()

        field3 = FieldBuilder("max_rss_gb", float).between(4.0, 128.0).default(16.0).build()

        # Build section
        section = (
            SectionBuilder("embeddings")
            .add_field(field1)
            .add_field(field2)
            .add_field(field3)
            .build()
        )

        # Validate
        schema = ConfigSchema([section])
        config = {"embeddings": {"fps": 5.0, "backend": "cuda", "max_rss_gb": 32.0}}
        is_valid, errors = schema.validate(config)
        assert is_valid is True, f"Validation failed: {errors}"

    def test_partial_config_with_defaults(self):
        """Test validation with partial config (some fields have defaults)."""
        field1 = FieldBuilder("fps", float).between(0.1, 30.0).default(1.0).build()
        field2 = (
            FieldBuilder("backend", str).choices("cpu", "cuda").default("cpu").optional().build()
        )

        section = SectionBuilder("embeddings").add_field(field1).add_field(field2).build()

        schema = ConfigSchema([section])

        # Only provide one field - the other is optional
        config = {"embeddings": {"fps": 2.0}}
        is_valid, errors = schema.validate(config)
        # Both fields should be valid (one provided, one is optional)
        assert is_valid is True, f"Validation failed: {errors}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
