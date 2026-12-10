"""Pydantic request/response contracts (app/schemas/*)."""

import pytest
from pydantic import ValidationError

from app.schemas.auth_schema import LoginRequest, RegisterRequest, TokenResponse
from app.schemas.clustering_schema import CleaningReport, KRange
from app.schemas.fahp_schema import CriteriaNode, FAHPRequest, PairwiseComparison
from app.schemas.sensitivity_schema import SensitivityResponse
from app.schemas.upload_schema import SuggestedMapping, UploadQuality
from app.schemas.vikor_schema import VikorDynamicRequest, VikorGlobalAlternative


# --------------------------------------------------------------- auth schema

def test_register_requires_exactly_one_company_path():
    with pytest.raises(ValidationError, match="exactly one"):
        RegisterRequest(email="a@b.com", password="secret123")
    with pytest.raises(ValidationError, match="exactly one"):
        RegisterRequest(
            email="a@b.com",
            password="secret123",
            company_name="Bank A",
            join_code="ABCDEFGHJK",
        )


@pytest.mark.parametrize("field", ["company_name", "join_code"])
def test_register_accepts_either_path(field):
    payload = RegisterRequest(
        email="a@b.com", password="secret123", **{field: "  x  "}
    )
    assert getattr(payload, field) == "  x  "


def test_register_treats_whitespace_only_as_absent():
    with pytest.raises(ValidationError, match="exactly one"):
        RegisterRequest(
            email="a@b.com",
            password="secret123",
            company_name="   ",
            join_code="\t",
        )


def test_register_enforces_field_lengths():
    with pytest.raises(ValidationError):
        RegisterRequest(email="a@b.com", password="12345", company_name="Bank A")
    with pytest.raises(ValidationError):
        RegisterRequest(email="ab", password="secret123", company_name="Bank A")


def test_login_requires_email_and_password():
    assert LoginRequest(email="a@b.com", password="x").password == "x"
    with pytest.raises(ValidationError):
        LoginRequest(email="a@b.com")


def test_token_response_defaults():
    token = TokenResponse(
        access_token="t",
        user_id=1,
        company_id=2,
        company_name="Bank",
        email="a@b.com",
    )
    assert token.token_type == "bearer"
    assert token.display_name is None
    assert token.join_code is None


# --------------------------------------------------------------- FAHP schema

def test_pairwise_comparison_requires_i_less_than_j():
    with pytest.raises(ValidationError, match="i < j"):
        PairwiseComparison(i=2, j=1, intensity=3)
    with pytest.raises(ValidationError, match="i < j"):
        PairwiseComparison(i=1, j=1, intensity=3)


@pytest.mark.parametrize("intensity", [0, 10])
def test_pairwise_intensity_is_1_to_9(intensity):
    with pytest.raises(ValidationError):
        PairwiseComparison(i=0, j=1, intensity=intensity)


def test_pairwise_default_preferred_is_i():
    assert PairwiseComparison(i=0, j=1, intensity=5).preferred == "i"


def _comparisons(n: int) -> list[dict]:
    return [
        {"i": i, "j": j, "intensity": 1}
        for i in range(n)
        for j in range(i + 1, n)
    ]


def test_fahp_request_accepts_a_complete_upper_triangle():
    request = FAHPRequest(
        n_criteria=3,
        comparisons=_comparisons(3),
        criteria_labels=["A", "B", "C"],
    )
    assert len(request.comparisons) == 3


@pytest.mark.parametrize("n", [1, 11])
def test_fahp_n_criteria_is_bounded(n):
    with pytest.raises(ValidationError):
        FAHPRequest(n_criteria=n, comparisons=_comparisons(2))


def test_fahp_rejects_incomplete_upper_triangle():
    with pytest.raises(ValidationError, match="require exactly 3 comparisons"):
        FAHPRequest(n_criteria=3, comparisons=_comparisons(3)[:2])


def test_fahp_rejects_duplicate_pair():
    duplicate = _comparisons(3) + [{"i": 0, "j": 1, "intensity": 2}]
    with pytest.raises(ValidationError, match="more than once"):
        FAHPRequest(n_criteria=3, comparisons=duplicate)


def test_fahp_rejects_out_of_range_pair():
    bad = _comparisons(3) + [{"i": 0, "j": 9, "intensity": 2}]
    with pytest.raises(ValidationError, match="outside the valid range"):
        FAHPRequest(n_criteria=3, comparisons=bad)


def test_fahp_labels_length_must_match_n_criteria():
    with pytest.raises(ValidationError, match="criteria_labels"):
        FAHPRequest(
            n_criteria=3,
            comparisons=_comparisons(3),
            criteria_labels=["A", "B"],
        )


def test_leaf_criteria_node_rejects_matrix_and_comparisons():
    with pytest.raises(ValidationError, match="must not supply"):
        CriteriaNode(label="leaf", matrix=[[1.0]])
    with pytest.raises(ValidationError, match="must not supply"):
        CriteriaNode(
            label="leaf",
            comparisons=[{"i": 0, "j": 1, "intensity": 1}],
        )


def test_internal_node_requires_exactly_one_of_matrix_or_comparisons():
    children = [CriteriaNode(label="a"), CriteriaNode(label="b")]
    with pytest.raises(ValidationError, match="neither"):
        CriteriaNode(label="root", children=children)
    with pytest.raises(ValidationError, match="BOTH"):
        CriteriaNode(
            label="root",
            children=children,
            matrix=[[1.0, 2.0], [0.5, 1.0]],
            comparisons=[{"i": 0, "j": 1, "intensity": 2}],
        )


def test_internal_node_matrix_must_match_child_count():
    children = [CriteriaNode(label="a"), CriteriaNode(label="b")]
    with pytest.raises(ValidationError, match="not 2x2"):
        CriteriaNode(
            label="root",
            children=children,
            matrix=[[1.0, 2.0, 3.0], [1 / 2, 1.0, 2.0], [1 / 3, 1 / 2, 1.0]],
        )


def test_internal_node_rejects_single_child():
    with pytest.raises(ValidationError, match="only one child"):
        CriteriaNode(
            label="root",
            children=[CriteriaNode(label="a")],
            matrix=[[1.0]],
        )


def test_internal_node_rejects_more_than_ten_children():
    children = [CriteriaNode(label=f"c{i}") for i in range(11)]
    with pytest.raises(ValidationError, match="n <= 10"):
        CriteriaNode(
            label="root",
            children=children,
            matrix=[[1.0 for _ in range(11)] for _ in range(11)],
        )


def test_valid_internal_node_accepts_comparisons():
    node = CriteriaNode(
        label="root",
        children=[CriteriaNode(label="a"), CriteriaNode(label="b")],
        comparisons=[{"i": 0, "j": 1, "intensity": 5}],
    )
    assert node.children is not None
    assert len(node.children) == 2


# ----------------------------------------------------------- upload & misc

def test_suggested_mapping_is_all_optional():
    mapping = SuggestedMapping()
    assert mapping.model_dump() == {
        "customer_id_field": None,
        "date_field": None,
        "amount_field": None,
        "transaction_id_field": None,
        "transaction_type_field": None,
    }


def test_upload_quality_defaults_kept_columns():
    quality = UploadQuality(
        date_parse_rate=1.0,
        amount_valid_rate=1.0,
        distinct_customers_in_sample=10,
        sample_rows=10,
    )
    assert quality.kept_columns == []


def test_cleaning_report_defaults_and_krange():
    report = CleaningReport(
        missing_required=0, non_numeric=0, non_positive=0
    )
    assert report.invalid_date == 0
    assert report.dedupe_key == "all_columns"
    assert KRange(min=2, max=6).model_dump() == {"min": 2, "max": 6}


def test_vikor_dynamic_request_is_fully_optional():
    payload = VikorDynamicRequest()
    assert payload.decision_matrix is None
    assert payload.criteria_types is None
    assert payload.target_vectors is None
    assert payload.alternative_labels is None


def test_vikor_global_alternative_rank_must_be_positive():
    with pytest.raises(ValidationError):
        VikorGlobalAlternative(
            alternative_index=0,
            alternative_label="A",
            S=0.1,
            R=0.1,
            Q=0.1,
            rank=0,
            is_valid_compromise=True,
        )


def test_sensitivity_response_requires_cells():
    with pytest.raises(ValidationError):
        SensitivityResponse(
            trs_full_percent=90.0,
            trs_unique_percent=88.0,
            baseline_v=0.5,
            baseline_beta=0.0,
            v_values=[0.0],
            beta_values=[0.0],
        )
