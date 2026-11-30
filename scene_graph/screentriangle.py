from __future__ import annotations

from typing import TYPE_CHECKING

from shape import Shape

if TYPE_CHECKING:
  from state import State


class ScreenTriangle(Shape):
  """Full-screen triangle emitted with no vertex buffer and no matrix
  group: vs_main generates (-1,-1), (3,-1), (-1,3) from @builtin(vertex_index)
  to cover any viewport aspect ratio in a single draw(3) call."""

  def __init__ (self, device: object = None) -> None:
    pass

  def draw (self, st: State) -> None:
    st.render_pass.draw(3, 1, 0, 0)
