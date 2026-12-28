from app.dense import embedding_text
from app.schema import Trial


def test_embedding_text_puts_short_fields_before_long_rules() -> None:
    trial = Trial(
        nct_id="NCT00000001",
        title="Title",
        conditions=("Asthma", "Cough"),
        summary="Summary",
        criteria="Inclusion:\nRules\nExclusion:\nSmokers",
    )
    assert embedding_text(trial) == "Title\nAsthma, Cough\nInclusion:\nRules\nSummary"
