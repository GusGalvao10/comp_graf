from __future__ import annotations

from typing import Any

import wgpu

import shaderutl as sutl
import wgslreflect
from uniformbuffer import _compute_layout, _pack_row


class Kernel:
  """Compute shader wrapper modeled after the GPGPU and particle-simulation
  slides: compiles a WGSL compute entry point with auto bind-group layout,
  reflects any @group(0) uniform struct (populated via set_value), builds
  reusable bind groups by WGSL variable name via bind(**resources), and
  records dispatch commands into a caller-owned GPUComputePassEncoder so
  multiple dispatches share one pass and one submit."""

  def __init__ (self, device: wgpu.GPUDevice, wgsl_path: str, entry_point: str = "main") -> None:
    self.device = device
    self.entry_point = entry_point
    code = sutl.readfile(wgsl_path)
    self.module: wgpu.GPUShaderModule = device.create_shader_module(code=code)
    self.pipeline: wgpu.GPUComputePipeline = device.create_compute_pipeline(
      layout="auto",
      compute={"module": self.module, "entry_point": entry_point},
    )

    clean = wgslreflect._strip_comments(code)
    structs = wgslreflect._parse_structs(clean)
    self._bindings: dict[str, tuple[int, int, str]] = {}
    self._uniform_binding: tuple[int, str] | None = None
    self._uniform_offsets: dict[str, int] = {}
    self._uniform_types: dict[str, str] = {}
    self._uniform_size: int = 0
    self._uniform_buffer: wgpu.GPUBuffer | None = None
    self._values: dict[str, Any] = {}
    self._uniform_dirty: bool = False

    for m in wgslreflect._BINDING_RE.finditer(clean):
      grp = int(m.group(1))
      binding = int(m.group(2))
      addr_space = (m.group(3) or "").strip()
      varname = m.group(4)
      type_expr = m.group(5).strip()
      if grp != 0:
        continue
      if addr_space == "uniform":
        raw_fields = structs.get(type_expr)
        if raw_fields is None:
          raise ValueError(f"Compute uniform '{varname}' references undeclared struct '{type_expr}'")
        schema = [(fn, wgslreflect._normalize_type(ft, structs)) for fn, ft in raw_fields]
        self._uniform_offsets, self._uniform_types, self._uniform_size = _compute_layout(schema)
        self._uniform_buffer = device.create_buffer(
          size=self._uniform_size,
          usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST,
        )
        self._uniform_binding = (binding, varname)
        self._uniform_dirty = True
      else:
        kind = "texture" if type_expr.startswith("texture") else "buffer"
        self._bindings[varname] = (grp, binding, kind)

  def set_value (self, name: str, value: Any) -> None:
    """Sets a field in this kernel's uniform parameter block."""
    if name not in self._uniform_offsets:
      raise ValueError(f"'{name}' is not a uniform field of compute kernel '{self.entry_point}'")
    self._values[name] = value
    self._uniform_dirty = True

  def flush_uniforms (self) -> None:
    """Uploads pending uniform parameter values to the GPU buffer."""
    if self._uniform_buffer is not None and self._uniform_dirty:
      data = _pack_row(self._values, self._uniform_types, self._uniform_offsets, self._uniform_size)
      self.device.queue.write_buffer(self._uniform_buffer, 0, data)
      self._uniform_dirty = False

  def bind (self, **resources: Any) -> wgpu.GPUBindGroup:
    """Creates a GPUBindGroup matching the kernel's @group(0) bindings by
    WGSL variable name (e.g. kernel.bind(pos_in=pos_a, pos_out=pos_b)).
    Automatically includes the kernel's own uniform block when declared."""
    entries: list[dict[str, Any]] = []
    if self._uniform_binding is not None and self._uniform_buffer is not None:
      ubinding, _ = self._uniform_binding
      entries.append({
        "binding": ubinding,
        "resource": {"buffer": self._uniform_buffer, "offset": 0, "size": self._uniform_size},
      })
    for name, obj in resources.items():
      if name not in self._bindings:
        raise ValueError(f"'{name}' is not a declared binding of compute kernel '{self.entry_point}'")
      _, binding, kind = self._bindings[name]
      if kind == "buffer":
        if hasattr(obj, "get_buffer"):
          buf = obj.get_buffer()
          size = obj.nbytes
          retain = getattr(obj, "retain", None)
          if retain is not None:
            retain()
        else:
          buf = obj
          size = obj.size
        entries.append({"binding": binding, "resource": {"buffer": buf, "offset": 0, "size": size}})
      else:
        view = obj.resource if hasattr(obj, "resource") else obj
        entries.append({"binding": binding, "resource": view})
    layout = self.pipeline.get_bind_group_layout(0)
    self.flush_uniforms()
    return self.device.create_bind_group(layout=layout, entries=entries)

  def dispatch (self, compute_pass: wgpu.GPUComputePassEncoder,
                bind_group: wgpu.GPUBindGroup,
                nx: int, ny: int = 1, nz: int = 1) -> None:
    """Records set_pipeline, set_bind_group(0, bind_group) and
    dispatch_workgroups(nx, ny, nz) into an open compute pass."""
    self.flush_uniforms()
    compute_pass.set_pipeline(self.pipeline)
    compute_pass.set_bind_group(0, bind_group)
    compute_pass.dispatch_workgroups(nx, ny, nz)
