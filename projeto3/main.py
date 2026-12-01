from __future__ import annotations

from pathlib import Path
import sys
import time
from typing import Any

DIRETORIO_PROJETO = Path(__file__).resolve().parent
DIRETORIO_RAIZ = DIRETORIO_PROJETO.parent
DIRETORIO_SCENE_GRAPH = DIRETORIO_RAIZ / "scene_graph"
DIRETORIO_SHADERS = DIRETORIO_PROJETO / "shaders"
CAMINHO_CUBEMAP = DIRETORIO_PROJETO / "assets" / "ambiente_sala.png"

for pasta in (str(DIRETORIO_PROJETO), str(DIRETORIO_SCENE_GRAPH)):
    if pasta not in sys.path:
        sys.path.insert(0, pasta)

import graphics_math as gm
import wgpu
from rendercanvas.glfw import RenderCanvas, loop

from algorithm import Algorithm
from camera3d import Camera3D
from framebuffer import Framebuffer
from pipeline import Pipeline
from pointlight import PointLight
from renderer import Renderer
from sampler import Sampler
from shader import Shader
from texcube import TexCube
from texdepth import TexDepth
from textureset import TextureSet

from cena import CenaProjeto3, construir_cena
from fisica_bolinhas import N_BOLINHAS


ALPHA_BLEND: dict[str, dict[str, str]] = {
    "color": {
        "operation": "add",
        "src_factor": "src-alpha",
        "dst_factor": "one-minus-src-alpha",
    },
    "alpha": {
        "operation": "add",
        "src_factor": "src-alpha",
        "dst_factor": "one-minus-src-alpha",
    },
}


def vbuf_pos() -> list[dict[str, Any]]:
    return [
        {
            "array_stride": 3 * 4,
            "step_mode": "vertex",
            "attributes": [{"format": "float32x3", "offset": 0, "var_name": "coord"}],
        }
    ]


def vbuf_pos_norm() -> list[dict[str, Any]]:
    return [
        {
            "array_stride": 3 * 4,
            "step_mode": "vertex",
            "attributes": [{"format": "float32x3", "offset": 0, "var_name": "coord"}],
        },
        {
            "array_stride": 3 * 4,
            "step_mode": "vertex",
            "attributes": [{"format": "float32x3", "offset": 0, "var_name": "normal"}],
        },
    ]


class MedidorDesempenho:

    def __init__(self, intervalo: float = 0.5) -> None:
        self.intervalo = intervalo
        self._ultimo_t = time.perf_counter()
        self._quadros = 0
        self.fps = 0.0
        self.ms = 0.0

    def registrar_quadro(self) -> bool:
        self._quadros += 1
        agora = time.perf_counter()
        dt = agora - self._ultimo_t
        if dt >= self.intervalo:
            self.fps = self._quadros / dt
            self.ms = 1000.0 * dt / self._quadros
            self._quadros = 0
            self._ultimo_t = agora
            return True
        return False


class AppProjeto3:

    RAIOS_PCF = [0, 1, 2, 4]
    TAMANHO_SHADOW_MAP = 1024

    def __init__(
        self,
        device: wgpu.GPUDevice,
        target_format: str,
        canvas: RenderCanvas | None = None,
    ) -> None:
        self.device = device
        self.target_format = target_format
        self.canvas = canvas

        self.amostras_msaa: int = 4
        self.idx_pcf: int = 2

        self.medidor = MedidorDesempenho()
        self._ultimo_t = time.perf_counter()

        self.algorithm = Algorithm(device)
        self.renderers: dict[int, Renderer] = {
            4: Renderer(device, depth_test=True, clear_value=(0.12, 0.14, 0.18, 1.0), sample_count=4),
            1: Renderer(device, depth_test=True, clear_value=(0.12, 0.14, 0.18, 1.0), sample_count=1),
        }

        self.camera = Camera3D(2.65, 2.15, 3.85)
        self.camera.set_center(0.22, 0.78, 0.0)
        self.camera.set_angle(42.0)
        self.camera.set_z_planes(0.1, 100.0)
        if canvas is not None:
            arcball = self.camera.create_arcball()
            arcball.attach(canvas)

        self.shadow_camera = Camera3D(3.8, 5.4, 2.8)
        self.shadow_camera.set_center(0.0, 0.45, 0.0)
        self.shadow_camera.set_up_dir(0.0, 1.0, 0.0)
        self.shadow_camera.set_angle(46.0)
        self.shadow_camera.set_z_planes(1.5, 14.0)

        self.light = PointLight(3.8, 5.4, 2.8, space="world")
        self.light.set_ambient(0.24, 0.26, 0.30)
        self.light.set_diffuse(0.96, 0.94, 0.89)
        self.light.set_specular(1.00, 0.99, 0.95)

        self.shd_skybox = Shader(device, str(DIRETORIO_SHADERS / "skybox.wgsl"), space="world")
        self.shd_skybox.set_vertex_buffers(vbuf_pos())

        self.shd_shadow = Shader(device, str(DIRETORIO_SHADERS / "shadow_depth.wgsl"), space="world")
        self.shd_shadow.set_vertex_buffers(vbuf_pos())

        self.shd_opaco = Shader(
            device, str(DIRETORIO_SHADERS / "objeto_sombra.wgsl"), light=self.light, space="world"
        )
        self.shd_opaco.set_vertex_buffers(vbuf_pos_norm())

        self.shd_gude = Shader(
            device, str(DIRETORIO_SHADERS / "bolinha_gude.wgsl"), light=self.light, space="world"
        )
        self.shd_gude.set_vertex_buffers(vbuf_pos_norm())

        self.shd_vidro = Shader(
            device, str(DIRETORIO_SHADERS / "pote_vidro.wgsl"), light=self.light, space="world"
        )
        self.shd_vidro.set_vertex_buffers(vbuf_pos_norm())

        # matriz de textura projetiva da luz (y invertido na WebGPU, z ja fica em [0, 1])
        trl = gm.translate(gm.mat4(1.0), gm.vec3(0.5, 0.5, 0.0))
        scl = gm.scale(gm.mat4(1.0), gm.vec3(0.5, -0.5, 1.0))
        mat_sombra = (
            trl
            @ scl
            @ self.shadow_camera.get_proj_matrix((1, 1))
            @ self.shadow_camera.get_view_matrix()
        )
        self.shd_opaco.set_value("shadow_matrix", mat_sombra)
        self.shd_gude.set_value("shadow_matrix", mat_sombra)

        self.cubemap = TexCube(device, "environment_texture", str(CAMINHO_CUBEMAP))
        self.env_sampler = Sampler(
            device,
            "environment_sampler",
            address_mode_u="clamp-to-edge",
            address_mode_v="clamp-to-edge",
            mag_filter="linear",
            min_filter="linear",
        )

        self.smap = TexDepth(
            device, "shadow_texture", self.TAMANHO_SHADOW_MAP, self.TAMANHO_SHADOW_MAP
        )
        self.shadow_sampler = Sampler(
            device,
            "shadow_sampler",
            address_mode_u="clamp-to-edge",
            address_mode_v="clamp-to-edge",
            mag_filter="linear",
            min_filter="linear",
            compare="less-equal",
        )

        tex_set_env = TextureSet([self.cubemap, self.env_sampler])
        tex_set_sombra = TextureSet([self.smap, self.shadow_sampler])
        tex_set_gude = TextureSet([self.cubemap, self.env_sampler, self.smap, self.shadow_sampler])

        self.shd_skybox.add_texture_set(tex_set_env)
        self.shd_vidro.add_texture_set(tex_set_env)
        self.shd_opaco.add_texture_set(tex_set_sombra)
        self.shd_gude.add_texture_set(tex_set_gude)

        self.pipelines_shadow: dict[int, Pipeline] = {
            r: Pipeline(
                self.shd_shadow,
                None,
                primitive={"cull_mode": "back"},
                depth_stencil={
                    "format": "depth32float",
                    "depth_bias": 600,
                    "depth_bias_slope_scale": float(max(2, 2 * r)),
                },
            )
            for r in self.RAIOS_PCF
        }

        # cria os pipelines de 1x e 4x MSAA para poder alternar com a tecla m
        self.pipelines_msaa: dict[int, dict[str, Pipeline]] = {}
        for amostras in (1, 4):
            ms = {"count": amostras}
            self.pipelines_msaa[amostras] = {
                "skybox": Pipeline(
                    self.shd_skybox,
                    target_format,
                    primitive={"cull_mode": "none"},
                    depth_stencil={"depth_write_enabled": False},
                    multisample=ms,
                ),
                "opaco": Pipeline(
                    self.shd_opaco,
                    target_format,
                    primitive={"cull_mode": "back"},
                    multisample=ms,
                ),
                "gude": Pipeline(
                    self.shd_gude,
                    target_format,
                    primitive={"cull_mode": "back"},
                    multisample=ms,
                ),
                "vidro_tras": Pipeline(
                    self.shd_vidro,
                    target_format,
                    primitive={"cull_mode": "front"},
                    depth_stencil={"depth_write_enabled": False},
                    blend=ALPHA_BLEND,
                    multisample=ms,
                ),
                "vidro_frente": Pipeline(
                    self.shd_vidro,
                    target_format,
                    primitive={"cull_mode": "back"},
                    depth_stencil={"depth_write_enabled": False},
                    blend=ALPHA_BLEND,
                    multisample=ms,
                ),
            }

        pips_ini = self.pipelines_msaa[self.amostras_msaa]
        raio_pcf_ini = self.RAIOS_PCF[self.idx_pcf]
        self.cena: CenaProjeto3 = construir_cena(
            device=device,
            shd_opaco=self.shd_opaco,
            shd_gude=self.shd_gude,
            shd_vidro=self.shd_vidro,
            pip_skybox=pips_ini["skybox"],
            pip_opaco=pips_ini["opaco"],
            pip_gude=pips_ini["gude"],
            pip_vidro_tras=pips_ini["vidro_tras"],
            pip_vidro_frente=pips_ini["vidro_frente"],
            pip_shadow=self.pipelines_shadow[raio_pcf_ini],
            tex_set_env=tex_set_env,
            tex_set_sombra=tex_set_sombra,
            tex_set_gude=tex_set_gude,
        )

        self.aplicar_pcf(raio_pcf_ini)

        self.shadow_fb = Framebuffer(
            color_attachments=[],
            depth_stencil_attachment={
                "view": self.smap.resource,
                "depth_clear_value": 1.0,
                "depth_load_op": "clear",
                "depth_store_op": "store",
            },
        )

    def aplicar_msaa(self, amostras: int) -> None:
        self.amostras_msaa = amostras
        pips = self.pipelines_msaa[amostras]
        self.cena.no_skybox.set_pipeline(pips["skybox"])
        self.cena.no_grupo_base.set_pipeline(pips["opaco"])
        self.cena.no_grupo_gudes.set_pipeline(pips["gude"])
        self.cena.no_pote_tras.set_pipeline(pips["vidro_tras"])
        self.cena.no_pote_frente.set_pipeline(pips["vidro_frente"])

    def aplicar_pcf(self, raio_pcf: int) -> None:
        self.shd_opaco.set_value("pcf", raio_pcf)
        self.shd_gude.set_value("pcf", raio_pcf)
        self.cena.raiz_sombras.set_pipeline(self.pipelines_shadow[raio_pcf])

    def atualizar_titulo(self) -> None:
        if self.canvas is None:
            return
        lado_pcf = 2 * self.RAIOS_PCF[self.idx_pcf] + 1
        self.canvas.set_title(
            f"Projeto 3 | MSAA {self.amostras_msaa}x | PCF {lado_pcf}x{lado_pcf} | "
            f"Bolinhas n={N_BOLINHAS} | {self.medidor.fps:.1f} FPS ({self.medidor.ms:.2f} ms)"
        )

    def renderizar_quadro(self, target_texture: wgpu.GPUTexture, dt: float | None = None) -> None:
        if dt is None:
            agora = time.perf_counter()
            dt = min(agora - self._ultimo_t, 0.1)
            self._ultimo_t = agora

        self.cena.scene.update(dt)
        self.algorithm.render_pass(self.shadow_fb, self.cena.shadow_scene, self.shadow_camera)
        self.renderers[self.amostras_msaa].render(target_texture, self.cena.scene, self.camera)

        if self.medidor.registrar_quadro():
            self.atualizar_titulo()

    def tratar_tecla(self, tecla: str) -> None:
        if tecla == "r":
            self.cena.fisica.derramar()
        elif tecla == "m":
            novo_msaa = 1 if self.amostras_msaa == 4 else 4
            self.aplicar_msaa(novo_msaa)
        elif tecla == "p":
            self.idx_pcf = (self.idx_pcf + 1) % len(self.RAIOS_PCF)
            self.aplicar_pcf(self.RAIOS_PCF[self.idx_pcf])
        self.atualizar_titulo()


def main() -> None:
    canvas = RenderCanvas(
        size=(1080, 680),
        title="Projeto 3 | Pote de Vidro com Bolinhas de Gude",
        update_mode="continuous",
        max_fps=60,
    )

    adapter = wgpu.gpu.request_adapter_sync()
    device = adapter.request_device_sync()

    context = canvas.get_context("wgpu")
    target_format = context.get_preferred_format(device.adapter)
    context.configure(device=device, format=target_format)

    app = AppProjeto3(device, target_format, canvas=canvas)
    app.atualizar_titulo()

    def on_draw() -> None:
        target = context.get_current_texture()
        app.renderizar_quadro(target)

    def on_key(event: dict[str, Any]) -> None:
        app.tratar_tecla(event["key"])

    canvas.add_event_handler(on_key, "key_down")
    canvas.request_draw(on_draw)
    loop.run()


if __name__ == "__main__":
    main()
