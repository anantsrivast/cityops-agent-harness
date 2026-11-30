from cityops_harness.context import (
    blob_path,
    blob_reference,
    is_offloaded_blob,
    new_blob_id,
    offload_decision,
    parse_blob_references,
)


def test_offload_decision_keeps_small_results_inline():
    assert offload_decision(1_999) == "inline"
    assert offload_decision(2_000) == "offload"
    assert offload_decision(10, max_inline_chars=5) == "offload"


def test_blob_ids_are_opaque_and_unique():
    a, b = new_blob_id(), new_blob_id()
    assert a != b
    assert len(a) == 12 and a.isalnum()


def test_reference_round_trips_through_model_text():
    ref = blob_reference("abc123def456")
    text = f"The inspection dump is large; I stored it at {ref} for later."
    assert parse_blob_references(text) == ["abc123def456"]


def test_parser_ignores_lookalikes_and_finds_many():
    text = (
        "see harness://blob/aaaaaaaaaaaa and harness://blob/bbbbbbbbbbbb "
        "but not http://blob/cccccccccccc nor harness://skill/dddddddddddd"
    )
    assert parse_blob_references(text) == ["aaaaaaaaaaaa", "bbbbbbbbbbbb"]


def test_parser_deduplicates_repeated_references():
    text = "harness://blob/aaaaaaaaaaaa then again harness://blob/aaaaaaaaaaaa"
    assert parse_blob_references(text) == ["aaaaaaaaaaaa"]


def test_offloaded_blobs_are_excluded_from_promotion():
    # The Path-1 x offloading interaction the review flags as unmeasured.
    assert is_offloaded_blob(blob_path("abc123def456")) is True
    assert is_offloaded_blob("/inbox/Harbor Bridge/1.md") is False
    assert blob_path("abc123def456").startswith("/tool_out/")
