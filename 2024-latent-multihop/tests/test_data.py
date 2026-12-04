import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "latent_mini"))
import data  # noqa: E402

ROW = {
    "uid": "7", "fact_comp_type": "birthcity of novel's author",
    "e1.value": "Nineteen Eighty-Four", "e2.value": "George Orwell", "e3.value": "Motihari",
    "e3.aliases": "(('Motihari',),)",
    "mu.template": "the author of the novel {}", "r2.template": "{} was born in the city of",
    "r2(r1(e1)).prompt": "The author of the novel Nineteen Eighty-Four was born in the city of",
    "r2(e2).prompt": "George Orwell was born in the city of",
    "r2(r1(e1)).subject_cut.prompt": "The author of the novel Nineteen Eighty-Four",
    "r2(r1(e1')).subject_cut.prompt": "The author of the novel Kavita Di Bhumika",
    "r2(r1'(e1)).subject_cut.prompt": "The filmmaker of Nineteen Eighty-Four",
    "cot.r1(e1).prompt": "The author of the novel Nineteen Eighty-Four is George Orwell. The author of the novel Nineteen Eighty-Four was born in the city of",
    "cot.r1(e1).r2(e2).prompt": "x",
}


def test_composition_matches_csv_row():
    r = data.check_composition([ROW])
    assert r == {"n": 1, "two_hop_match": 1, "one_hop_match": 1, "cut_match": 1}


def test_composition_detects_mismatch():
    bad = dict(ROW, **{"r2(e2).prompt": "George Orwell was born in"})
    assert data.check_composition([bad])["one_hop_match"] == 0


def test_to_record_fields():
    rec = data.to_record(ROW)
    assert rec["uid"] == 7 and rec["e3_aliases"] == ["Motihari"]
    assert rec["cut"] == "The author of the novel Nineteen Eighty-Four" and rec["cut_ent"] != rec["cut"] != rec["cut_rel"]
