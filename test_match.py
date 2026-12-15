import numpy as np
import pytest
from ranking import compare, skills, cosine, bm25
from benchmark import relevance
from app import extract_pdf


def test_overlap():
    rows = compare("C++ Python SQL", ["Java developer", "Python SQL AWS"])
    assert rows[0]["absent"] == ["aws"]
    assert rows[0]["matched"] == ["python", "sql"]
    assert skills("JavaScript C# C++") == {"javascript", "c#", "c++"}


def test_ranking():
    for method in (cosine, bm25):
        assert method("python", ["SQL", "Python"])[1] > 0
        assert method("python", ["SQL", "Python"])[0] == 0
    assert list(relevance([3, 1, 4, 2, 5])) == [3, 1, 4, 2, 0]
    with pytest.raises(ValueError):
        relevance([1, 2, 3, 3, 4])


def test_limits():
    with pytest.raises(ValueError):
        compare("", ["job"])
    with pytest.raises(ValueError):
        extract_pdf(b"bad")


def test_grouping():
    pytest.importorskip("tensorflow")
    from train import prepare, fixture
    rows = list(fixture())
    rows[0]["applicant_id"] = rows[1]["applicant_id"]
    rows[1]["job_id"] = rows[2]["job_id"]
    data, parts = prepare(rows + [rows[0]])
    assert len(data) == 60
    assert any({0, 1, 2}.issubset(p) for p in parts)
    with pytest.raises(ValueError):
        prepare(rows + [dict(rows[0], match_label=2)])
    with pytest.raises(ValueError):
        prepare([dict(r, job_id="shared") for r in rows])


def test_network():
    tf = pytest.importorskip("tensorflow")
    from train import build, MaskedMax
    model = build(20)
    assert len([l for l in model.layers if isinstance(l, tf.keras.layers.Bidirectional)]) == 1
    assert model.output_shape == (None, 3)
    assert np.allclose(MaskedMax()(tf.constant([[[-3.], [0.]]]), mask=tf.constant([[True, False]])), -3)
