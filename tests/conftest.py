import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--run-pretrained", action="store_true", help="run the tests that download real model weights")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("--run-pretrained"):
        return
    skip: pytest.MarkDecorator = pytest.mark.skip(reason="needs --run-pretrained")
    for item in items:
        if "pretrained" in item.keywords:
            item.add_marker(skip)
