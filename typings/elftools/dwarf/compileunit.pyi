from collections.abc import Iterator

from elftools.dwarf.die import DIE

class CompileUnit:
	cu_offset: int
	def get_top_DIE(self) -> DIE: ...
	def iter_DIEs(self) -> Iterator[DIE]: ...
