from io import BytesIO
import pytest

import environment_monitor as em


def test_load_environment_empty_file_raises():
    with pytest.raises(Exception):
        em.load_environment_data(BytesIO(b""))


def test_load_environment_wrong_headers_raises():
    wrong = "foo,bar\n1,2".encode()
    with pytest.raises(Exception):
        em.load_environment_data(BytesIO(wrong))
