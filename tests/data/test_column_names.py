"""ColumnNames gives each column one name."""

from src.data.models import ColumnNames


def test_each_column_has_one_name():
    """Two members with the same value make one an alias; rename, don't alias."""
    aliases = {
        name: member.name
        for name, member in ColumnNames.__members__.items()
        if name != member.name
    }

    assert aliases == {}
