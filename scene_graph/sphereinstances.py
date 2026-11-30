from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import wgpu

from grid import Grid
from shape import Shape

if TYPE_CHECKING:
  from state import State


class SphereInstances(Shape):
  """Unit sphere rendered `count` times in a single instanced draw_indexed
  call, without per-node matrix commits. Designed for vertex pulling where
  vs_main reads each instance's center/color from a storage buffer using
  @builtin(instance_index). Vertex slots: 0=coord, 1=normal (reuses coord)."""

  def __init__ (self, device: wgpu.GPUDevice, count: int,
                nstack: int = 8, nslice: int = 4) -> None:
    self.count = count
    grid = Grid(nstack, nslice)
    self.nind: int = grid.index_count()
    coord = np.empty(3 * grid.vertex_count(), dtype="float32")
    param = grid.get_coords()
    nc = 0
    for i in range(0, 2 * grid.vertex_count(), 2):
      theta = param[i + 0] * 2.0 * math.pi
      phi = param[i + 1] * math.pi
      coord[nc + 0] = math.sin(theta) * math.sin(math.pi - phi)
      coord[nc + 1] = math.cos(math.pi - phi)
      coord[nc + 2] = math.cos(theta) * math.sin(math.pi - phi)
      nc += 3
    self.coord_vbo: wgpu.GPUBuffer = device.create_buffer_with_data(
      data=coord, usage=wgpu.BufferUsage.VERTEX
    )
    self.ibo: wgpu.GPUBuffer = device.create_buffer_with_data(
      data=grid.get_indices(), usage=wgpu.BufferUsage.INDEX
    )

  def set_count (self, count: int) -> None:
    self.count = count

  def draw (self, st: State) -> None:
    st.render_pass.set_vertex_buffer(0, self.coord_vbo)
    st.render_pass.set_vertex_buffer(1, self.coord_vbo)
    st.render_pass.set_index_buffer(self.ibo, wgpu.IndexFormat.uint32)
    st.render_pass.draw_indexed(self.nind, self.count, 0, 0, 0)
