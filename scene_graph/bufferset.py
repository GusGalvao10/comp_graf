from __future__ import annotations

from typing import TYPE_CHECKING, Any

from appearance import Appearance

if TYPE_CHECKING:
  from state import State


class BufferSet(Appearance):
  """Named bundle of TexBuffer resources bound as read-only storage buffers
  in a render shader (e.g. vertex pulling of particle positions written by
  a compute shader). Must be registered via Shader.add_buffer_set before use."""

  def __init__ (self, items: list[Any]) -> None:
    self.items = items

  def load (self, st: State) -> None:
    st.get_shader().bind_buffer_set(st, self)

  def unload (self, st: State) -> None:
    st.get_shader().unbind_buffer_set(st)
