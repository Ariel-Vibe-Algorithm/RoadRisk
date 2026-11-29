"""Tests for src.roadrisk_data using small synthetic CBS accident rows."""
import pandas as pd
import pytest

from src.roadrisk_data import (
    EXPECTED_COLUMNS,
    build_segment_panel,
    clean_interurban,
    day_type_counts,
    load_accidents,
)


def accident(pk, sug_dereh=4, road=1, km=123, year=2024, shaa=33, weekday=2,
             humra=3, weather=1, yom_layla=1):
    """One raw CBS row. km is in CBS units (hundreds of metres)."""
    row = dict.fromkeys(EXPECTED_COLUMNS, 0)
    row.update(pk_teuna_fikt=pk, SUG_DEREH=sug_dereh, KVISH1=road, KM=km,
               SHNAT_TEUNA=year, HODESH_TEUNA=1, SHAA=shaa, YOM_BASHAVUA=weekday,
               HUMRAT_TEUNA=humra, MEZEG_AVIR=weather, YOM_LAYLA=yom_layla, SUG_YOM=4)
    return row


def test_clean_keeps_only_placeable_interurban():
    raw = pd.DataFrame([
        accident(1),                                  # kept
        accident(2, sug_dereh=1),                     # urban: dropped
        accident(3, km=None),                         # no km: dropped
        accident(4, km=-5),                           # negative km: dropped
    ])
    clean, report = clean_interurban(raw)
    assert list(clean["pk_teuna_fikt"]) == [1]
    assert report["interurban"] == 3
    assert report["dropped_no_road_or_km"] == 1
    assert report["dropped_negative_km"] == 1


def test_km_units_and_segment():
    clean, _ = clean_interurban(pd.DataFrame([accident(1, road=6, km=2185)]))
    row = clean.iloc[0]
    assert row["km"] == pytest.approx(218.5)          # 2185 hundreds of metres
    assert row["segment_start_km"] == 218
    assert row["segment"] == "6-218"


@pytest.mark.parametrize("shaa, hour, block", [(1, 0, 0), (33, 8, 2), (96, 23, 7)])
def test_quarter_hour_slots_map_to_hour_and_block(shaa, hour, block):
    clean, _ = clean_interurban(pd.DataFrame([accident(1, shaa=shaa)]))
    assert clean.iloc[0]["hour"] == hour
    assert clean.iloc[0]["block"] == block


def test_day_type_severity_and_unknown_weather():
    raw = pd.DataFrame([
        accident(1, weekday=6, humra=1, weather=9),   # Friday, fatal, weather unknown
        accident(2, weekday=7, humra=3, weather=2),   # Saturday, light, rain
    ])
    clean, _ = clean_interurban(raw)
    assert list(clean["day_type"]) == [1, 2]
    assert list(clean["severe"]) == [1, 0]
    assert pd.isna(clean.loc[0, "weather"])           # unknown is missing, not a category
    assert list(clean["is_rain"]) == [0, 1]


def test_day_type_counts_cover_the_year():
    counts = day_type_counts(2024)                    # leap year
    assert sum(counts.values()) == 366
    assert counts[1] == 52 and counts[2] == 52        # Fridays and Saturdays in 2024


def test_panel_has_zeros_and_keeps_every_accident():
    raw = pd.DataFrame([
        accident(1, road=1, km=10, shaa=33),          # segment 1-0, block 2
        accident(2, road=1, km=15, shaa=34),          # same segment and block
        accident(3, road=1, km=50, shaa=80),          # segment 1-4, block 6
    ])
    clean, _ = clean_interurban(raw)
    panel = build_segment_panel(clean)
    # road 1 spans km 0-5, so segments 1-0, 1-2, 1-4 (1-2 never had an accident)
    assert set(panel["segment"]) == {"1-0", "1-2", "1-4"}
    assert len(panel) == 3 * 1 * 8 * 3                # segments x years x blocks x day types
    assert panel["accidents"].sum() == 3
    cell = panel[(panel["segment"] == "1-0") & (panel["block"] == 2) & (panel["day_type"] == 0)]
    assert cell["accidents"].item() == 2
    assert panel.loc[panel["segment"] == "1-2", "accidents"].sum() == 0


def test_panel_starts_at_lowest_km_not_zero():
    raw = pd.DataFrame([accident(1, road=3, km=2300), accident(2, road=3, km=2330)])
    panel = build_segment_panel(clean_interurban(raw)[0])
    assert set(panel["segment"]) == {"3-230", "3-232"}


def test_load_rejects_changed_schema(tmp_path):
    good = pd.DataFrame([accident(1)])
    good.to_csv(tmp_path / "h20241331data.csv", index=False)
    assert len(load_accidents(tmp_path)) == 1
    good.drop(columns="KM").to_csv(tmp_path / "h20231331data.csv", index=False)
    with pytest.raises(ValueError, match="columns differ"):
        load_accidents(tmp_path)
