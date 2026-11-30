from __future__ import annotations
from dataclasses import dataclass
import wgpu

from cube import Cube
from node import Node
from phongmaterial import PhongMaterial
from pipeline import Pipeline
from scene import Scene
from shader import Shader
from skybox import SkyBox, SkyBoxTransform
from sphere import Sphere
from textureset import TextureSet
from transform import Transform

from fisica_bolinhas import N_BOLINHAS, SimulacaoBolinhasEngine
from geometria import PoteVidro

@dataclass
class CenaProjeto3:

    scene: Scene                       # grafo principal
    shadow_scene: Scene                # sombras 
    raiz_sombras: Node                 # raiz da passada das sombras 
    no_skybox: Node                    
    no_grupo_base: Node               
    no_grupo_gudes: Node               # nó das 50 bolinhas de gude 
    no_pote_tras: Node                 
    no_pote_frente: Node               
    fisica: SimulacaoBolinhasEngine    # motor fisico na CPU (usei a tecla "r" para iniciar a animação)


def construir_cena(
    device: wgpu.GPUDevice,
    shd_opaco: Shader,
    shd_gude: Shader,
    shd_vidro: Shader,
    pip_skybox: Pipeline,
    pip_opaco: Pipeline,
    pip_gude: Pipeline,
    pip_vidro_tras: Pipeline,
    pip_vidro_frente: Pipeline,
    pip_shadow: Pipeline,
    tex_set_env: TextureSet,
    tex_set_sombra: TextureSet,
    tex_set_gude: TextureSet,
) -> CenaProjeto3:
    
    cubo = Cube(device)                          # cubo unitário 
    esfera_gude = Sphere(device, 26, 30)         # esferas das 50 bolinhas
    esfera_fosca = Sphere(device, 36, 40)        # esfera fosca maior
    pote_vidro = PoteVidro(device, n_fatias=48)  
    skybox_shape = SkyBox(device)                



    # base com cor amarronzada pq ela é melhor para ver as sombras
    mat_base = PhongMaterial(0.46, 0.36, 0.26)
    mat_base.set_specular(0.16, 0.14, 0.12)
    mat_base.set_shininess(20.0)
    shd_opaco.add_material(mat_base)

    # retangulo embaixo da esfera marrom
    mat_retangulo_fosco = PhongMaterial(0.20, 0.22, 0.26)
    mat_retangulo_fosco.set_specular(0.03, 0.03, 0.03)
    mat_retangulo_fosco.set_shininess(8.0)
    shd_opaco.add_material(mat_retangulo_fosco)

    
    mat_esfera_fosca = PhongMaterial(0.50, 0.21, 0.13)
    mat_esfera_fosca.set_specular(0.03, 0.03, 0.03)
    mat_esfera_fosca.set_shininess(8.0)
    shd_opaco.add_material(mat_esfera_fosca)

    # bolinhas de gude com um tom esverdeado 
    mat_gude = PhongMaterial(0.006, 0.080, 0.030)  
    mat_gude.set_specular(1.0, 1.0, 1.0)           # brilho de vidro
    mat_gude.set_shininess(140.0)                  
    shd_gude.add_material(mat_gude)

    
    mat_vidro = PhongMaterial(0.24, 0.38, 0.36, opacity=0.04)
    mat_vidro.set_specular(1.0, 1.0, 1.0)
    mat_vidro.set_shininess(160.0)
    shd_vidro.add_material(mat_vidro)

    # criacao dos nos
    trf_base = Transform()
    trf_base.translate(0.0, -0.28, 0.0)
    trf_base.scale(4.8, 0.28, 3.8)
    no_base = Node(None, trf_base, [mat_base], [cubo])
    
    altura_retangulo = 0.34
    trf_retangulo_fosco = Transform()
    trf_retangulo_fosco.translate(1.38, 0.0, -0.22)
    trf_retangulo_fosco.scale(0.92, altura_retangulo, 0.78)
    no_retangulo_fosco = Node(None, trf_retangulo_fosco, [mat_retangulo_fosco], [cubo])

    raio_fosca = 0.36
    trf_esfera_fosca = Transform()
    trf_esfera_fosca.translate(1.38, altura_retangulo + raio_fosca, -0.22)
    trf_esfera_fosca.scale(raio_fosca, raio_fosca, raio_fosca)
    no_esfera_fosca = Node(None, trf_esfera_fosca, [mat_esfera_fosca], [esfera_fosca])

    # como cada no so pode ter um pai, criamos um nó para a cena principal e um nó para shadow_scene
    # mas os dois usam as mesmas transformações

    nos_bolinhas: list[Node] = []
    nos_bolinhas_sombra: list[Node] = []
    transforms_bolinhas: list[Transform] = []
    for _ in range(N_BOLINHAS):
        trf = Transform()  # atualizado todo quadro para a engine de simulacao
        nos_bolinhas.append(Node(None, trf, None, [esfera_gude]))
        nos_bolinhas_sombra.append(Node(None, trf, None, [esfera_gude]))
        transforms_bolinhas.append(trf)

    
    no_skybox = Node(pip_skybox, SkyBoxTransform(), [tex_set_env], [skybox_shape])
    no_grupo_base = Node(
        pip_opaco,
        apps=[tex_set_sombra],
        nodes=[no_base, no_retangulo_fosco, no_esfera_fosca],
    )
    no_grupo_gudes = Node(pip_gude, apps=[tex_set_gude, mat_gude], nodes=nos_bolinhas)

    no_pote_tras = Node(pip_vidro_tras, None, [tex_set_env, mat_vidro], [pote_vidro])
    no_pote_frente = Node(pip_vidro_frente, None, [tex_set_env, mat_vidro], [pote_vidro])

    raiz_principal = Node(
        None,
        nodes=[
            no_skybox,
            no_grupo_base,
            no_grupo_gudes,
            no_pote_tras,
            no_pote_frente,
        ],
    )
    scene = Scene(raiz_principal)

    #Shadow map, contem apenas os projetores opacos
    no_base_sombra = Node(None, trf_base, None, [cubo])
    no_retangulo_sombra = Node(None, trf_retangulo_fosco, None, [cubo])
    no_fosca_sombra = Node(None, trf_esfera_fosca, None, [esfera_fosca])
    raiz_sombras = Node(
        pip_shadow,
        nodes=[no_base_sombra, no_retangulo_sombra, no_fosca_sombra, *nos_bolinhas_sombra],
    )
    shadow_scene = Scene(raiz_sombras)

    
    fisica = SimulacaoBolinhasEngine(transforms_bolinhas)
    # registra o motor na cena para atualizar as bolinhas a cada quadro
    scene.add_engine(fisica)

    return CenaProjeto3(
        scene=scene,
        shadow_scene=shadow_scene,
        raiz_sombras=raiz_sombras,
        no_skybox=no_skybox,
        no_grupo_base=no_grupo_base,
        no_grupo_gudes=no_grupo_gudes,
        no_pote_tras=no_pote_tras,
        no_pote_frente=no_pote_frente,
        fisica=fisica,
    )
