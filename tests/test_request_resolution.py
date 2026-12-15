from talent_market_scout.request_resolution import resolve_clarification_fields


def test_explicit_answers_override_conflicting_model_resolution():
    result = resolve_clarification_fields(
        original_role="Engineer",
        original_location="Texas",
        original_country_code="us",
        answers={
            "role_specialization": "software",
            "location_scope": "all of Texas",
            "work_mode": "any",
        },
        model_role="Engineer",
        model_location="Austin, Texas",
        model_country_code="us",
    )
    assert result["role"] == "Software Engineer"
    assert result["location"] == "Texas, USA"
    assert result["country_code"] == "us"
    assert result["work_mode"] == "any"


def test_blank_answer_does_not_allow_model_to_invent_replacement():
    result = resolve_clarification_fields(
        original_role="Engineer",
        original_location="Texas",
        original_country_code="us",
        answers={"role_specialization": "", "location_scope": ""},
        model_role="Software Engineer",
        model_location="Austin, Texas",
        model_country_code="us",
    )
    assert result["role"] == "Engineer"
    assert result["location"] == "Texas"


def test_semantically_duplicate_clarification_questions_are_collapsed():
    from talent_market_scout.request_resolution import merge_clarification_questions

    merged = merge_clarification_questions(
        [
            "Which discipline do you mean by 'Engineer' (for example, software or civil)?",
            "Should I search all of Texas, or a particular city/metro area?",
        ],
        [
            "Which discipline do you mean by 'Engine: (for example, software, civil, mechanical)?",
            "Do you mean a particular metro area or the whole state of Texas?",
        ],
    )
    assert len(merged) == 2
    assert merged[0].startswith("Which discipline")
    assert merged[1].startswith("Should I search")


def test_question_field_mapping_maps_role_and_geography_separately():
    from talent_market_scout.request_resolution import clarification_question_field

    assert clarification_question_field("Which discipline do you mean by Engineer?") == "role_specialization"
    assert clarification_question_field("Should I search all of Texas or one city?") == "location_scope"


def test_already_resolved_fields_are_not_asked_again():
    from talent_market_scout.request_resolution import merge_clarification_questions

    merged = merge_clarification_questions(
        ["Which discipline do you mean by Engineer?", "Should I search all of Texas?"],
        ["What work mode do you prefer?"],
        already_resolved_fields={"work_mode"},
    )
    assert merged == ["Which discipline do you mean by Engineer?", "Should I search all of Texas?"]
