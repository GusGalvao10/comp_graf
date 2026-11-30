from __future__ import annotations

import graphics_math as gm
from material import Material


class PBRMaterial(Material):
  """Physically-based metallic/roughness material for Cook-Torrance BRDF.

  Carries base_color (linear RGB), opacity, metallic in [0,1], and
  roughness in [0,1]. All setters bump the Material revision counter so
  every Shader sharing this instance re-uploads its uniform block."""

  def __init__ (self, r: float, g: float, b: float,
                metallic: float = 0.0, roughness: float = 0.5,
                opacity: float = 1.0) -> None:
    Material.__init__(
      self,
      base_color=gm.vec3(r, g, b),
      opacity=opacity,
      metallic=metallic,
      roughness=roughness,
    )

  def set_base_color (self, r: float, g: float, b: float) -> None:
    self.set("base_color", gm.vec3(r, g, b))

  def set_metallic (self, metallic: float) -> None:
    self.set("metallic", metallic)

  def set_roughness (self, roughness: float) -> None:
    self.set("roughness", roughness)

  def set_opacity (self, opacity: float) -> None:
    self.set("opacity", opacity)
