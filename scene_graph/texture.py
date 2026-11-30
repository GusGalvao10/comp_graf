from __future__ import annotations

from PIL import Image
import numpy as np
import graphics_math as gm
import wgpu

class Texture:
  """2D texture bound to `varname`. Content comes from one source:
  `filename` loads an image, `texel` fills a 1x1 solid color, otherwise a
  blank `width` x `height` texture is created (usable as an off-screen
  render target via RENDER_ATTACHMENT). A pure resource-holder - no
  load/unload of its own, see TextureSet."""

  def __init__ (self, device: wgpu.GPUDevice, varname: str, filename: str | None,
                texel: gm.FloatArray | None = None, width: int = 1, height: int = 1,
                format: str = "rgba8unorm-srgb") -> None:
    """Builds and uploads the GPU texture and its view from the given
    source (image file, solid `texel` color, or blank render-target texture)."""
    self.device = device
    self.varname = varname
    self.format = format
    data: np.ndarray | None = None
    if filename:
      # sem inverter: a linha 0 da imagem e a linha 0 da textura, ou seja
      # (s,t) = (0,0) e o canto SUPERIOR esquerdo, como manda a convencao da
      # WebGPU. Toda geometria daqui (Disk, Square, Quad, Cube, Sphere)
      # gera t crescendo para baixo, de acordo.
      img = Image.open(filename)
      img = img.convert("RGBA")
      data = np.array(img)
      width, height = img.size
    elif texel is None:
      data = None
    elif np.shape(texel) == (3,):
      width, height = 1, 1
      data = np.array([[[texel[0]*255, texel[1]*255, texel[2]*255, 255]]], dtype='uint8')
    elif np.shape(texel) == (4,):
      width, height = 1, 1
      data = np.array([[[texel[0]*255, texel[1]*255, texel[2]*255, texel[3]*255]]], dtype='uint8')
    else:
      raise RuntimeError("Invalid Texture parameters")
    self.width: int = width
    self.height: int = height

    self._usage = (
      wgpu.TextureUsage.TEXTURE_BINDING
      | wgpu.TextureUsage.COPY_DST
      | wgpu.TextureUsage.RENDER_ATTACHMENT
      | wgpu.TextureUsage.COPY_SRC
    )
    self.tex: wgpu.GPUTexture = device.create_texture(
      size=(width, height, 1), format=self.format, usage=self._usage,
    )
    if data is not None:
      device.queue.write_texture(
        {"texture": self.tex}, data.tobytes(),
        {"bytes_per_row": width * 4, "rows_per_image": height}, (width, height, 1),
      )
    self.view: wgpu.GPUTextureView = self.tex.create_view()

  def resize (self, width: int, height: int) -> bool:
    """Reallocates the blank GPU texture and view when the target size
    changes. Returns True if resized (callers must re-register any
    TextureSet containing this Texture so its bind group sees the new view)."""
    if width == self.width and height == self.height:
      return False
    self.tex.destroy()
    self.width = width
    self.height = height
    self.tex = self.device.create_texture(
      size=(width, height, 1), format=self.format, usage=self._usage,
    )
    self.view = self.tex.create_view()
    return True

  def get_format (self) -> str:
    return self.format

  def get_texture (self) -> wgpu.GPUTexture:
    return self.tex

  def get_width (self) -> int:
    return self.width

  def get_height (self) -> int:
    return self.height

  @property
  def resource (self) -> wgpu.GPUTextureView:
    """The GPU resource TextureSet/Shader.add_texture_set binds - this
    texture's view."""
    return self.view
