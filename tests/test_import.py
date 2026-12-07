import meshmanager


def test_import_and_version():
    assert isinstance(meshmanager.__version__, str)
    assert meshmanager.__version__ == "0.0.15"
