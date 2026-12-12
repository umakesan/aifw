"""Select an existing reader from product settings."""

from collections.abc import Mapping
from typing import Literal

from aifw.core.contracts import Contract
from aifw.documents.extraction import Reader


class ReaderSettings(Contract):
    reader: Literal["docling", "datalab"] = "docling"

    def select(self, readers: Mapping[str, Reader]) -> Reader:
        if self.reader not in readers:
            raise ValueError(f"The configured reader is unavailable: {self.reader}")
        return readers[self.reader]
