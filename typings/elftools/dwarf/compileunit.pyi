from collections.abc import Iterator
from typing import Literal

from elftools.dwarf.die import DIE

class CompileUnit:
	cu_offset: int
	def get_top_DIE(self) -> DIE: ...
	def iter_DIEs(self) -> Iterator[DIE]: ...
	def __getitem__(self, name: Literal["address_size"]) -> int: ...
